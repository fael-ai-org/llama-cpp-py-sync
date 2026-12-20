import json
import subprocess
from pathlib import Path

import pytest

from llama_cpp_py_sync._cffi_bindings import MTMD_REQUIRED_SYMBOLS, ffi, get_binding_health
from llama_cpp_py_sync.llama import Llama
from llama_cpp_py_sync.multimodal import (
    AudioValidationError,
    MultimodalCancelledError,
    MultimodalContext,
    MultimodalPrompt,
    ProjectorCompatibilityError,
    _check_cancelled,
)

ROOT = Path(__file__).resolve().parents[1]


def test_generated_audio_cffi_surface_is_complete():
    assert ffi.sizeof("struct mtmd_gen_audio_info") > 0
    assert ffi.sizeof("struct mtmd_helper_gen_audio_inp") > 0
    bindings = (ROOT / "src" / "llama_cpp_py_sync" / "_cffi_bindings.py").read_text()
    assert "int32_t mtmd_helper_gen_audio_step_gen(" in bindings
    assert "mtmd_helper_gen_audio_get_output" in MTMD_REQUIRED_SYMBOLS


@pytest.mark.native
def test_packaged_native_mtmd_matches_generated_abi():
    try:
        health = get_binding_health(require_mtmd=True)
    except RuntimeError as exc:
        pytest.skip(f"Native llama.cpp/mtmd libraries are unavailable: {exc}")

    assert health == {
        "llama": True,
        "mtmd": True,
        "missing_mtmd_symbols": [],
    }


def test_source_manifest_bindings_and_version_use_one_commit():
    manifest = json.loads(
        (ROOT / "src" / "llama_cpp_py_sync" / "native_manifest.json").read_text()
    )
    bindings = (ROOT / "src" / "llama_cpp_py_sync" / "_cffi_bindings.py").read_text()
    version = (ROOT / "src" / "llama_cpp_py_sync" / "_version.py").read_text()
    expected_sha = manifest["llama_cpp_commit"]
    assert expected_sha in bindings
    assert expected_sha[:7] in version

    vendor_checkout = ROOT / "vendor" / "llama.cpp"
    if (vendor_checkout / ".git").is_dir():
        vendor_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=vendor_checkout, text=True
        ).strip()
        assert vendor_sha == expected_sha


@pytest.mark.parametrize("input_audio,output_audio", [(True, False), (False, True), (False, False)])
def test_audio_projector_input_and_output_capabilities(monkeypatch, tmp_path, input_audio, output_audio):
    projector = tmp_path / "audio-mmproj.gguf"
    projector.write_bytes(b"gguf")

    class Caps:
        inp_vision = False
        inp_audio = input_audio
        gen_audio = output_audio

    class Params:
        use_gpu = False
        print_timings = False
        n_threads = 1
        flash_attn_type = 0
        warmup = False
        image_min_tokens = -1
        image_max_tokens = -1
        batch_max_tokens = 1024
        progress_callback = None
        progress_callback_user_data = None

    class Info:
        type = int(output_audio)
        sample_rate = 24000 if output_audio else 0
        model_variant = None

    class Lib:
        def mtmd_get_cap_from_file(self, _path):
            return Caps()

        def mtmd_context_params_default(self):
            return Params()

        def mtmd_init_from_file(self, *_args):
            return object()

        def mtmd_support_vision(self, _ctx):
            return False

        def mtmd_support_audio(self, _ctx):
            return input_audio

        def mtmd_gen_audio_get_info(self, _ctx):
            return Info()

        def mtmd_get_audio_sample_rate(self, _ctx):
            return 16000

        def mtmd_get_marker(self, _ctx):
            return b"<__media__>"

        def mtmd_decode_use_mrope(self, _ctx):
            return False

        def mtmd_decode_use_non_causal(self, *_args):
            return False

        def mtmd_free(self, _ctx):
            pass

    class FFI:
        NULL = None

        @staticmethod
        def string(value):
            return value

    model = type(
        "Model", (), {"_model": object(), "_ctx": object(), "model_path": "model.gguf"}
    )()
    monkeypatch.setattr("llama_cpp_py_sync.multimodal.get_ffi", lambda: FFI())
    monkeypatch.setattr("llama_cpp_py_sync.multimodal.get_mtmd_lib", lambda: Lib())
    if not input_audio and not output_audio:
        with pytest.raises(ProjectorCompatibilityError):
            MultimodalContext(model, projector, warmup=False)
        return
    with MultimodalContext(model, projector, warmup=False) as context:
        assert context.supports_audio is input_audio
        assert not context.supports_vision
        assert context.capabilities["audio_generation"] is output_audio
        assert context.capabilities["projector_type"] == ("audio-generation" if output_audio else "audio")


def test_public_audio_methods_and_capability_api_exist():
    assert callable(Llama.get_embeddings)
    assert callable(Llama.transcribe)
    assert callable(Llama.generate_audio)
    assert callable(Llama.get_capabilities)


def test_runtime_does_not_branch_on_model_names():
    sources = "\n".join(
        (ROOT / "src" / "llama_cpp_py_sync" / name).read_text().lower()
        for name in ("llama.py", "multimodal.py")
    )
    for model_name in ("qwen", "whisper", "parakeet", "pockettts", "granite"):
        assert model_name not in sources


def test_missing_explicit_projector_is_clear(tmp_path):
    model = type("Model", (), {"model_path": str(tmp_path / "model.gguf")})()
    with pytest.raises(FileNotFoundError, match="Projector file not found"):
        MultimodalContext._resolve_projector_path(model, tmp_path / "missing.gguf", True)


def test_audio_cancellation_is_deterministic():
    with pytest.raises(MultimodalCancelledError, match="cancelled"):
        _check_cancelled(lambda: True)


def test_empty_in_memory_audio_is_rejected_before_native_decode():
    context = object.__new__(MultimodalContext)
    context._closed = False
    context._ctx = object()
    context._ffi = type("FFI", (), {"NULL": None})()
    context.limits = type("Limits", (), {"max_audio_bytes": 1024})()
    with pytest.raises(AudioValidationError, match="must not be empty"):
        context.create_audio_bitmap(b"")


def test_audio_prompt_cleanup_is_idempotent():
    freed = []

    class Lib:
        def mtmd_input_chunks_free(self, value):
            freed.append(("chunks", value))

        def mtmd_bitmap_free(self, value):
            freed.append(("bitmap", value))

    context = type("Context", (), {"_ffi": type("FFI", (), {"NULL": None})(), "_lib": Lib()})()
    prompt = MultimodalPrompt(context, "chunks", ["audio"])
    prompt.close()
    prompt.close()
    assert freed == [("chunks", "chunks"), ("bitmap", "audio")]


def test_audio_request_preserves_native_defaults_and_requested_temperature():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from llama_cpp_py_sync._cffi_bindings import ffi
    from llama_cpp_py_sync.llama import Llama

    defaults = ffi.new("struct mtmd_helper_gen_audio_inp *")
    defaults.speed = 1.0
    defaults.loudness = -16.0
    defaults.cfg_scale = 1.5
    defaults.flow_steps = 12
    captured = {}

    def reject_after_capture(_helper, value):
        captured.update(speed=float(value.speed), loudness=float(value.loudness),
                        cfg_scale=float(value.cfg_scale), flow_steps=int(value.flow_steps),
                        temperature=float(value.temp), prompt=ffi.string(value.prompt),
                        seed=int(value.seed), out_type=int(value.out_type))
        return 1

    native = SimpleNamespace(
        mtmd_gen_audio_get_info=Mock(return_value=SimpleNamespace(type=1)),
        mtmd_helper_gen_audio_init=Mock(return_value=object()),
        mtmd_helper_gen_audio_inp_default=Mock(return_value=defaults[0]),
        mtmd_helper_gen_audio_set_input=Mock(side_effect=reject_after_capture),
        mtmd_helper_gen_audio_free=Mock(),
    )
    context = SimpleNamespace(_ffi=ffi, _lib=native, _ctx=object())
    model = SimpleNamespace(_ctx=object(), _ffi=ffi, _model=object(),
                            _lib=SimpleNamespace(llama_model_chat_template=lambda *_args: ffi.NULL),
                            _clear_context_state=Mock(),
                            _configure_generation_sampler=Mock(), _set_abort_callback=Mock(),
                            _get_multimodal_context=Mock(return_value=context))
    with pytest.raises(ValueError, match="rejected the requested options"):
        Llama.generate_audio(model, "Hello", temperature=0.25, seed=42)
    assert captured == dict(speed=1.0, loudness=-16.0, cfg_scale=1.5, flow_steps=12,
                            temperature=0.25, prompt=b"Hello", seed=42, out_type=1)
    native.mtmd_helper_gen_audio_inp_default.assert_called_once_with()
    native.mtmd_helper_gen_audio_free.assert_called_once()
    model._set_abort_callback.assert_called_with(None)
