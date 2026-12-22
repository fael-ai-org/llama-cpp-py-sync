import base64
from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_cpp_py_sync._cffi_bindings import ffi
from llama_cpp_py_sync.multimodal import (
    ImageValidationError,
    MultimodalLimits,
    _decode_data_url,
    _normalise_content,
    _validate_image,
    _validate_image_chunk_ids,
)

PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _video_context(*, frames=3, fail=False, duration=3):
    from llama_cpp_py_sync.multimodal import MultimodalContext
    native = SimpleNamespace(callback=None, closed=[], buffers=[], index=0)
    def metadata(buf, size, options, out):
        out.type, out.duration, out.width, out.height, out.n_frames = 3, duration, 160, 120, 12
        return 0
    def lazy(ctx, identifier, data, callback):
        native.callback = callback
        return ffi.cast("mtmd_bitmap *", 3)
    def read(video, bitmap, text):
        bitmap[0], text[0] = ffi.NULL, ffi.NULL
        if native.index >= frames * 2:
            return -1
        if native.index % 2:
            bitmap[0] = ffi.cast("mtmd_bitmap *", 20 + native.index)
        else:
            buffer = ffi.new("char[]", f"[{native.index // 2}m0.00s]".encode())
            native.buffers.append(buffer)
            text[0] = buffer
        native.index += 1
        return 0
    def tokenize(ctx, chunks, text, bitmaps, count):
        assert count == 1
        for i in range(frames * 2 + 1):
            bitmap, timestamp = ffi.new("mtmd_bitmap **"), ffi.new("char **")
            status = native.callback(i, ffi.NULL, bitmap, timestamp)
            if status < 0:
                return 0 if status == -1 else 7
            if bitmap[0] != ffi.NULL:
                native.closed.append(("decoded_frame", bitmap[0]))
            if fail:
                return 7
        raise AssertionError("callback did not terminate")
    lib = SimpleNamespace(
        mtmd_support_vision=lambda _: True, mtmd_get_marker=lambda _: ffi.new("char[]", b"<media>"),
        mtmd_helper_init_opt_default=lambda: ffi.new("struct mtmd_helper_init_opt *")[0],
        mtmd_helper_get_media_meta=metadata,
        mtmd_helper_video_init_from_buf=lambda *args: ffi.cast("mtmd_helper_video *", 2),
        mtmd_helper_video_get_info=lambda _: SimpleNamespace(n_frames=min(frames, 3), width=160, height=120, fps=1),
        mtmd_helper_video_read_next=read, mtmd_bitmap_init_lazy=lazy,
        mtmd_bitmap_set_is_video=lambda bitmap, value: setattr(native, "is_video", value),
        mtmd_input_chunks_init=lambda: ffi.cast("mtmd_input_chunks *", 4), mtmd_tokenize=tokenize,
        mtmd_input_chunks_free=lambda value: native.closed.append(("chunks", value)),
        mtmd_bitmap_free=lambda value: native.closed.append(("bitmap", value)),
        mtmd_helper_video_free=lambda value: native.closed.append(("video", value)),
    )
    context = object.__new__(MultimodalContext)
    context._ffi, context._lib = ffi, lib
    context._ctx, context._closed = ffi.cast("mtmd_context *", 1), False
    context.limits = MultimodalLimits()
    # This focused double exercises the C callback and ownership, not projector loading.
    context._progress_callback = None
    return context, native


def test_native_video_callback_keeps_timestamps_and_retires_each_owner_once():
    context, native = _video_context()
    prompt = context.tokenize_video_prompt("Describe <media>", b"encoded video")
    assert native.is_video is True
    assert prompt.media_info["decoded_frames"] == 3
    assert prompt.media_info["timestamp_text"] == ["[0m0.00s]", "[1m0.00s]", "[2m0.00s]"]
    assert prompt.media_info["audio_track"] == "NOT_ANALYZED"
    assert not any(kind in {"chunks", "bitmap", "video"} for kind, _ in native.closed)
    prompt.close()
    prompt.close()
    assert [kind for kind, _ in native.closed].count("video") == 1
    assert [kind for kind, _ in native.closed].count("chunks") == 1
    assert [kind for kind, _ in native.closed].count("bitmap") == 1
    context._closed = True


@pytest.mark.parametrize("cancelled,fail", [(True, False), (False, True)])
def test_video_failure_and_callback_cancellation_release_native_handles(cancelled, fail):
    from llama_cpp_py_sync.multimodal import MultimodalCancelledError, MultimodalError
    context, native = _video_context(fail=fail)
    def cancel():
        return cancelled and native.callback is not None
    error = MultimodalCancelledError if cancelled else MultimodalError
    with pytest.raises(error):
        context.tokenize_video_prompt("Describe <media>", b"encoded video", cancel_callback=cancel)
    assert [kind for kind, _ in native.closed].count("video") == 1
    assert [kind for kind, _ in native.closed].count("bitmap") == 1
    assert [kind for kind, _ in native.closed].count("chunks") == 1
    context._closed = True


@pytest.mark.parametrize("fps", [0, -1, True, float("nan"), float("inf"), 5])
def test_video_rejects_unbounded_frame_rates_before_native_decode(fps):
    from llama_cpp_py_sync.multimodal import VideoValidationError
    context, native = _video_context()
    with pytest.raises(VideoValidationError):
        context.tokenize_video_prompt("Describe <media>", b"encoded video", fps=fps)
    assert native.callback is None
    context._closed = True


def test_video_duration_and_frame_limits_are_not_silent_truncation():
    from llama_cpp_py_sync.multimodal import VideoValidationError
    context, native = _video_context(duration=31)
    with pytest.raises(VideoValidationError):
        context.tokenize_video_prompt("Describe <media>", b"encoded video")
    assert native.callback is None
    context._closed = True


def test_native_decoder_cannot_exceed_its_reported_frame_budget():
    from llama_cpp_py_sync.multimodal import VideoValidationError
    context, native = _video_context(frames=3)
    context.limits = MultimodalLimits(max_video_frames=2)
    context._lib.mtmd_helper_video_get_info = lambda _: SimpleNamespace(n_frames=2, width=160, height=120, fps=.5)
    with pytest.raises(VideoValidationError, match="frame limit"):
        context.tokenize_video_prompt("Describe <media>", b"encoded video", fps=.5)
    assert [kind for kind, _ in native.closed].count("video") == 1
    assert [kind for kind, _ in native.closed].count("chunks") == 1
    assert [kind for kind, _ in native.closed].count("bitmap") == 2  # Rejected frame and owned lazy bitmap.
    context._closed = True


@pytest.mark.parametrize("vision,helper,expected", [
    (True, True, True), (True, False, False), (False, True, False),
])
def test_native_video_readiness_requires_the_actual_helper(vision, helper, expected):
    context, _ = _video_context()
    context._lib.mtmd_support_vision = lambda _: vision
    context._lib.mtmd_helper_support_video = lambda _: helper
    assert context.supports_video is expected
    context._closed = True


def test_legacy_vision_library_does_not_imply_video_readiness():
    context, _ = _video_context()
    assert context.supports_video is False
    context._closed = True


@pytest.mark.parametrize('kind,mrope,expected', [
    (0, True, ((7,), (8,))), (1, False, ((7,), (8,))),
    (1, True, ((7, 9, 8, 0), (7, 10, 9, 0)))])
def test_chunk_decoder_positions_preserve_native_axes(kind, mrope, expected):
    from llama_cpp_py_sync.multimodal import MultimodalChunk

    def fill(image, start, positions):
        for i in range(2):
            positions[i].t, positions[i].x, positions[i].y, positions[i].z = start, start + i + 1, start + i + 2, 0
    lib = SimpleNamespace(mtmd_input_chunk_get_type=lambda _: kind,
        mtmd_input_chunk_get_n_tokens=lambda _: 2, mtmd_input_chunk_get_n_pos=lambda _: 1,
        mtmd_decode_use_mrope=lambda _: mrope, mtmd_input_chunk_get_tokens_image=lambda _: 1,
        mtmd_helper_image_get_decoder_pos=fill)
    prompt = SimpleNamespace(_ffi=ffi, _lib=lib, _ensure_open=lambda: None,
                             _context=SimpleNamespace(_ctx=1))
    chunk = MultimodalChunk(prompt, 1)
    assert chunk.decoder_positions(7) == expected
    assert chunk.n_pos == 1  # It is deliberately not the number of image rows.
    for start in (-1, True, 2**31):
        with pytest.raises(ValueError):
            chunk.decoder_positions(start)


def test_projector_cache_checks_cancellation_and_forwards_load_callback(monkeypatch):
    from unittest.mock import Mock

    from llama_cpp_py_sync import multimodal
    from llama_cpp_py_sync.llama import Llama

    model = SimpleNamespace(_multimodal_context=None, _multimodal_context_options=None)
    context = object()
    construct = Mock(return_value=context)
    monkeypatch.setattr(multimodal, 'MultimodalContext', construct)
    cancel = Mock(return_value=False)
    assert Llama._get_multimodal_context(model, None, discover_projector=True, use_gpu=False,
                                        cancel_callback=cancel) is context
    assert construct.call_args.kwargs['cancel_callback'] is cancel
    cancel.return_value = True
    with pytest.raises(multimodal.MultimodalCancelledError):
        Llama._get_multimodal_context(model, None, discover_projector=True, use_gpu=False,
                                      cancel_callback=cancel)
    construct.assert_called_once()


def test_multiple_crops_preserve_each_image_identity_in_order():
    _validate_image_chunk_ids([b"image-0", b"image-1"],
                              [b"image-0", b"image-0", b"image-1", b"image-1"])
    _validate_image_chunk_ids([], [])


@pytest.mark.parametrize("observed", [
    [b"image-0", b"image-0"],
    [b"image-1", b"image-0"],
    [b"image-0", b"image-1", b"image-0"],
    [b"image-0", None, b"image-1"],
    [b"image-0", b"unknown", b"image-1"],
])
def test_missing_reordered_or_unidentified_images_are_rejected(observed):
    from llama_cpp_py_sync.multimodal import MultimodalError
    with pytest.raises(MultimodalError, match="preserve every supplied image in order"):
        _validate_image_chunk_ids([b"image-0", b"image-1"], observed)


def test_mtmd_cffi_types_are_present():
    assert ffi.sizeof("struct mtmd_context_params") > 0
    assert ffi.sizeof("struct mtmd_decoder_pos") == 16
    assert ffi.typeof("mtmd_progress_callback").kind == "function"
    assert ffi.typeof("mtmd_bitmap_lazy_callback").kind == "function"
    assert ffi.typeof("mtmd_helper_post_decode_callback").kind == "function"


def test_png_data_url_and_ordered_parts():
    limits = MultimodalLimits(max_images=2)
    data_url = "data:image/png;base64," + base64.b64encode(PNG_1X1).decode("ascii")
    payload = _decode_data_url(data_url, limits)
    assert payload.mime_type == "image/png"
    assert (payload.width, payload.height) == (1, 1)

    text, images = _normalise_content(
        [
            {"type": "text", "text": "before"},
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": "after"},
        ],
        limits,
        "<__media__>",
    )
    assert text == "before<__media__>after"
    assert len(images) == 1


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_image", "mime_type": "image/gif", "data": b"x"},
        {"type": "input_image", "mime_type": "image/png", "data": b""},
        {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,not-base64"}},
    ],
)
def test_invalid_image_parts_are_rejected(part):
    with pytest.raises(ImageValidationError):
        _normalise_content([part], MultimodalLimits(), "<__media__>")


def test_corrupt_image_and_limits_are_rejected():
    with pytest.raises(ImageValidationError):
        _validate_image("image/png", b"not-an-image", MultimodalLimits())
    with pytest.raises(ImageValidationError):
        _validate_image(
            "image/png", PNG_1X1, MultimodalLimits(max_image_bytes=len(PNG_1X1) - 1)
        )
    with pytest.raises(ImageValidationError):
        _normalise_content(
            [{"type": "text", "text": "<__media__>"}],
            MultimodalLimits(),
            "<__media__>",
        )


def test_projector_discovery_patterns(tmp_path: Path):
    from llama_cpp_py_sync.multimodal import MultimodalContext

    model_path = tmp_path / "vision-model.gguf"
    projector = tmp_path / "vision-model-mmproj.gguf"
    model_path.write_bytes(b"model")
    projector.write_bytes(b"projector")

    model = type("Model", (), {"model_path": str(model_path)})()
    resolved = MultimodalContext._resolve_projector_path(model, None, True)
    assert resolved == projector.resolve()


def test_media_library_required_only_after_projector_discovery(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from llama_cpp_py_sync import multimodal

    def unavailable():
        raise RuntimeError("incompatible media library")

    model = SimpleNamespace(model_path=str(tmp_path / "text.gguf"), _ctx=object(), _model=object())
    monkeypatch.setattr(multimodal, "get_mtmd_lib", unavailable)
    with pytest.raises(FileNotFoundError):
        multimodal.MultimodalContext(model)
    with pytest.raises(FileNotFoundError):
        multimodal.MultimodalContext(model, tmp_path / "missing.gguf")
    projector = tmp_path / "text-mmproj.gguf"
    projector.write_bytes(b"projector")
    with pytest.raises(RuntimeError, match="incompatible media library"):
        multimodal.MultimodalContext(model)
    with pytest.raises(RuntimeError, match="incompatible media library"):
        multimodal.MultimodalContext(model, projector)
