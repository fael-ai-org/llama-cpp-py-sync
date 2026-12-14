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
