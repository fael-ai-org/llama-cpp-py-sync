"""Keep model implementations upstream and preserve the older transport scope."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_only_preexisting_transport_patch_is_packaged():
    assert {p.name for p in (ROOT / "patches").glob("*.patch")} == {"rpc-stream.patch"}
    manifest = json.loads((ROOT / "src/llama_cpp_py_sync/native_manifest.json").read_text())
    assert [p["name"] for p in manifest["native_patches"]] == ["rpc-stream"]


def test_private_decision_extensions_are_not_published_as_public_bindings():
    from llama_cpp_py_sync.llama import Llama

    bindings = (ROOT / "src/llama_cpp_py_sync/_cffi_bindings.py").read_text()
    for name in ("llama_batch_ext_set_pool_span", "llama_batch_ext_set_pool_span_type",
                 "llama_get_embeddings_pool_span", "llama_batch_ext_set_decision_order"):
        assert name + "(" not in bindings
    assert not hasattr(Llama, "score_decision_tokens")


def test_standard_build_has_no_alternate_native_source_profile():
    import inspect

    from scripts.build_llama_cpp import build_llama_cpp

    assert "native_profile" not in inspect.signature(build_llama_cpp).parameters
    assert not (ROOT / "scripts/native_profiles.py").exists()


def test_regenerated_bindings_preserve_preexisting_rpc_transport():
    from llama_cpp_py_sync._cffi_bindings import ffi

    assert ffi.sizeof("ggml_rpc_stream") > 0
    bindings = (ROOT / "src/llama_cpp_py_sync/_cffi_bindings.py").read_text()
    for name in ("ggml_backend_rpc_add_stream", "ggml_backend_rpc_serve_stream",
                 "ggml_backend_rpc_remove_stream"):
        assert name + "(" in bindings
