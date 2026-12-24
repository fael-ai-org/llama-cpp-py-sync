import subprocess
from pathlib import Path

import pytest

from scripts.apply_native_patches import apply
from scripts.gen_bindings import generate_cdef






def test_real_regeneration_uses_patched_vendor_headers(tmp_path):
    import sys
    root = Path(__file__).resolve().parents[1]
    vendor = root / "vendor/llama.cpp"
    if not (vendor / "include/llama.h").exists():
        pytest.skip("Vendored headers required for actual regeneration")
    output = tmp_path / "src/llama_cpp_py_sync/_cffi_bindings.py"
    subprocess.run([sys.executable, str(root / "scripts/gen_bindings.py"),
        "--vendor-path", str(vendor), "--output", str(output),
        "--project-root", str(tmp_path)], check=True, capture_output=True)
    generated = output.read_text(encoding="utf-8")
    compile(generated, str(output), "exec")
    assert "ggml_backend_rpc_serve_stream" in generated
    assert "retain_openmp_runtime" in generated


def test_binding_regeneration_retains_stream_layout_and_rpc_limits():
    root = Path(__file__).resolve().parents[1]
    header = root / "vendor/llama.cpp/ggml/include/ggml-rpc.h"
    if not header.exists():
        pytest.skip("Vendored headers required for regeneration check")
    generated = generate_cdef({"ggml-rpc.h": header})
    assert "typedef struct ggml_rpc_stream" in generated
    assert "ggml_backend_rpc_add_stream" in generated
    assert "ggml_backend_rpc_serve_stream" in generated
    assert "ggml_backend_rpc_remove_stream" in generated
    assert "#define GGML_RPC_MAX_SERVERS" in generated


@pytest.mark.parametrize("patch_crlf", [False, True])
@pytest.mark.parametrize("handshake_flags", [False, True])
@pytest.mark.parametrize("fallible_start", [False, True])
@pytest.mark.parametrize("dispatch_indent", [8, 12])
def test_native_patch_applies_once_and_rejects_conflicting_sources(
    tmp_path, monkeypatch, handshake_flags, fallible_start, patch_crlf, dispatch_indent
):
    root = Path(__file__).resolve().parents[1]
    vendor = root / "vendor/llama.cpp"
    if not (vendor / ".git").exists():
        pytest.skip("Vendored Git source required for patch acceptance")
    if patch_crlf:
        original_read = Path.read_bytes
        def read_patch(path):
            data = original_read(path)
            if path.name == "rpc-stream.patch":
                return data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            return data
        monkeypatch.setattr(Path, "read_bytes", read_patch)
    paths = ["ggml/include/ggml-rpc.h", "ggml/src/ggml-rpc/transport.h",
        "ggml/src/ggml-rpc/transport.cpp", "ggml/src/ggml-rpc/ggml-rpc.cpp"]
    for path in paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(["git", "show", "HEAD:" + path], cwd=vendor))
    transport = tmp_path / paths[2]
    old = b"impl(sockfd_t fd) : use_rdma(false), fd(fd) {}"
    new = b"impl(sockfd_t fd, bool listen_side = false) : use_rdma(false), listen_side(listen_side), fd(fd) {}"
    # Exercise both upstream constructor shapes on either pinned checkout.
    data = transport.read_bytes()
    assert old in data or new in data
    transport.write_bytes(data.replace(old, new) if handshake_flags else data.replace(new, old))
    rpc_source = tmp_path / paths[-1]
    source = rpc_source.read_text(encoding="utf-8")
    source = source.replace("\n            switch (cmd) {", "\n        switch (cmd) {")
    source = source.replace("\n        switch (cmd) {", "\n" + " " * dispatch_indent + "switch (cmd) {")
    if handshake_flags:
        source = source.replace("negotiate_hello(sock)", "negotiate_hello(sock, flags)")
    else:
        source = source.replace("negotiate_hello(sock, flags)", "negotiate_hello(sock)")
    if fallible_start:
        source = source.replace("void start(", "bool start(")
        source = source.replace("void rpc_dispatcher::start(", "bool rpc_dispatcher::start(")
    else:
        source = source.replace("bool start(", "void start(")
        source = source.replace("bool rpc_dispatcher::start(", "void rpc_dispatcher::start(")
    rpc_source.write_bytes(source.encode("utf-8"))
    apply(tmp_path)
    assert (b"listen_side(false), fd((sockfd_t)-1)" in transport.read_bytes()) == handshake_flags
    expected_handshake = "negotiate_hello(sock, flags)" if handshake_flags else "negotiate_hello(sock)"
    assert expected_handshake in rpc_source.read_text(encoding="utf-8")
    if fallible_start:
        patched = rpc_source.read_text(encoding="utf-8")
        assert "if (!dispatcher->start(endpoint, sock))" in patched
        assert "stream_names.erase(endpoint);" in patched
    after = {path: (tmp_path / path).read_bytes() for path in paths}
    apply(tmp_path)
    assert {path: (tmp_path / path).read_bytes() for path in paths} == after
    header = tmp_path / paths[0]
    header.write_bytes(header.read_text().replace("ggml_rpc_stream", "conflicting_rpc_stream").encode("utf-8"))
    with pytest.raises(subprocess.CalledProcessError):
        apply(tmp_path)


def test_failed_patch_check_prints_git_diagnostics(tmp_path, capfd):
    with pytest.raises(subprocess.CalledProcessError):
        apply(tmp_path)
    assert "ggml/include/ggml-rpc.h" in capfd.readouterr().err






def test_generated_manifest_fingerprints_each_packaged_native_patch(tmp_path):
    import hashlib
    import json

    from scripts.gen_bindings import generate_bindings_file

    patches = tmp_path / "patches"
    patches.mkdir()
    expected = {}
    for name, content in [("rpc-stream", b"rpc extension"),
                          ("granite-swa-shared-expert", b"shared expert compatibility"),
                          ("apertus-media", b"discrete media support")]:
        (patches / (name + ".patch")).write_bytes(content)
        expected[name] = hashlib.sha256(content).hexdigest()
    output = tmp_path / "src/llama_cpp_py_sync/_cffi_bindings.py"
    generate_bindings_file(tmp_path, tmp_path / "vendor", output, commit_sha="a" * 40)
    manifest = json.loads(output.with_name("native_manifest.json").read_text())
    assert {item["name"]: item["sha256"] for item in manifest["native_patches"]} == expected


def test_archive_inside_unrelated_repository_applies_transport(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    subprocess.run(["git", "init", str(parent)], check=True, capture_output=True)
    archive = parent / "archive"
    source = Path(__file__).resolve().parents[1] / "vendor/llama.cpp"
    if not (source / ".git").exists():
        pytest.skip("Vendored Git source required for patch acceptance")
    paths = ["ggml/include/ggml-rpc.h", "ggml/src/ggml-rpc/transport.h",
             "ggml/src/ggml-rpc/transport.cpp", "ggml/src/ggml-rpc/ggml-rpc.cpp"]
    for name in paths:
        target = archive / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(["git", "show", "HEAD:" + name], cwd=source))
    apply(archive)
    assert "ggml_backend_rpc_serve_stream" in (archive / paths[0]).read_text()
    apply(archive)
    assert not (parent / "ggml").exists()
