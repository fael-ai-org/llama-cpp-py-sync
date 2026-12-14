from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.build_llama_cpp import (
    _codesign_macos_package_dylibs,
    _copy_linux_cuda_runtime_sos,
    _copy_linux_dependency_sos,
    _copy_linux_runtime_so,
    _preferred_linux_library_name,
    get_cmake_args,
)


def _runtime_symlink(link: Path, target: str) -> None:
    try:
        link.symlink_to(target)
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("Windows session lacks symlink creation privilege; run on Linux or privileged Windows")
        raise


def test_all_wheel_builds_disable_native_cpu_optimization(monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    backends = {
        "cuda": (False, None),
        "rocm": (False, None),
        "vulkan": (False, None),
        "metal": (False, None),
        "blas": (False, None),
    }

    args = get_cmake_args(backends)

    assert args.count("-DGGML_NATIVE=OFF") == 1


def test_wheel_builds_enable_rpc_without_servers_curl_or_rdma(monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    backends = {
        "cuda": (False, None),
        "rocm": (False, None),
        "vulkan": (False, None),
        "metal": (False, None),
        "blas": (False, None),
    }

    args = get_cmake_args(backends)

    assert "-DLLAMA_BUILD_SERVER=OFF" in args
    assert "-DLLAMA_CURL=OFF" in args
    assert "-DGGML_RPC=ON" in args
    assert "-DGGML_RPC_RDMA=OFF" in args
    assert "-DLLAMA_BUILD_TOOLS=OFF" in args


def test_macos_dylibs_are_resigned_after_loader_path_changes(tmp_path, monkeypatch) -> None:
    first = tmp_path / "libFirst.dylib"
    second = tmp_path / "libSecond.dylib"
    first.touch()
    second.touch()
    calls = []

    class Result:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(args, **kwargs):
        calls.append(args)
        return Result()

    monkeypatch.setattr("scripts.build_llama_cpp.subprocess.run", fake_run)

    _codesign_macos_package_dylibs(Path(tmp_path))

    assert calls == [
        ["codesign", "--force", "--sign", "-", str(first)],
        ["codesign", "--force", "--sign", "-", str(second)],
    ]


def test_linux_runtime_symlink_is_materialized_once_under_soname(tmp_path) -> None:
    source_dir = tmp_path / "cuda"
    package_dir = tmp_path / "package"
    source_dir.mkdir()
    package_dir.mkdir()
    versioned = source_dir / "libcublas.so.12.8.5.5"
    versioned.write_bytes(b"cuda-library")
    soname = source_dir / "libcublas.so.12"
    _runtime_symlink(soname, versioned.name)

    assert _copy_linux_runtime_so(soname, package_dir, runtime_name="libcublas.so.12")

    packaged = list(package_dir.iterdir())
    assert [path.name for path in packaged] == ["libcublas.so.12"]
    assert packaged[0].read_bytes() == b"cuda-library"
    assert not packaged[0].is_symlink()


def test_linux_library_fallback_prefers_abi_name() -> None:
    aliases = [
        Path("libggml-cuda.so.0.19.0"),
        Path("libggml-cuda.so"),
        Path("libggml-cuda.so.0"),
    ]

    assert _preferred_linux_library_name(aliases) == "libggml-cuda.so.0"


@pytest.mark.parametrize("abi", ["0", "1", "2"])
@pytest.mark.parametrize("runtime_name", ["libcudart.so.12", "libnccl.so.2"])
def test_linux_cuda_runtime_bundling_tracks_backend_soname(tmp_path, monkeypatch, abi, runtime_name) -> None:
    package = tmp_path / "package"
    toolkit = tmp_path / "toolkit"
    package.mkdir()
    toolkit.mkdir()
    backend = package / f"libggml-cuda.so.{abi}"
    backend.touch()
    runtime = toolkit / runtime_name
    runtime.write_bytes(b"redistributable-runtime")
    calls = []

    def inspect(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0, stderr="", stdout=(
            f"{runtime_name} => {runtime} (0x123)\n"
            "libcuda.so.1 => not found\n"
        ))

    monkeypatch.setattr("scripts.build_llama_cpp._linux_cuda_library_dirs", lambda: [toolkit])
    monkeypatch.setattr("scripts.build_llama_cpp.subprocess.run", inspect)
    assert _copy_linux_cuda_runtime_sos(package) == 1
    assert (package / runtime.name).read_bytes() == runtime.read_bytes()
    assert not (package / "libcuda.so.1").exists()
    assert calls[0][0] == ["ldd", str(backend)]
    assert calls[0][1]["env"]["LD_LIBRARY_PATH"] == str(toolkit)


@pytest.mark.parametrize("failure", ["missing", "ambiguous", "inspection", "unresolved", "copy"])
@pytest.mark.parametrize("runtime_name", ["libcublas.so.12", "libnccl.so.2"])
def test_linux_cuda_runtime_bundling_rejects_incomplete_packages(tmp_path, monkeypatch, failure, runtime_name) -> None:
    package = tmp_path / "package"
    package.mkdir()
    if failure != "missing":
        (package / "libggml-cuda.so.1").touch()
    if failure == "ambiguous":
        (package / "libggml-cuda.so.0").touch()
    runtime = tmp_path / runtime_name
    runtime.touch()
    result = SimpleNamespace(returncode=1 if failure == "inspection" else 0, stderr="",
                             stdout=runtime_name + " => " + (
                                 "not found" if failure == "unresolved" else str(runtime)))
    monkeypatch.setattr("scripts.build_llama_cpp._linux_cuda_library_dirs", lambda: [])
    monkeypatch.setattr("scripts.build_llama_cpp.subprocess.run", lambda *a, **k: result)
    if failure == "copy":
        monkeypatch.setattr("scripts.build_llama_cpp._copy_linux_runtime_so", lambda *a, **k: False)
    with pytest.raises(RuntimeError):
        _copy_linux_cuda_runtime_sos(package)


def test_linux_build_aliases_produce_one_soname_copy(tmp_path, monkeypatch) -> None:
    build_dir = tmp_path / "build" / "bin"
    package_dir = tmp_path / "package"
    build_dir.mkdir(parents=True)
    package_dir.mkdir()

    llama = build_dir / "libllama.so"
    llama.write_bytes(b"llama")
    _runtime_symlink(build_dir / "libllama.so.0", llama.name)
    _runtime_symlink(build_dir / "libllama.so.0.0.1", llama.name)

    cuda = build_dir / "libggml-cuda.so.0.19.0"
    cuda.write_bytes(b"large-cuda-library")
    _runtime_symlink(build_dir / "libggml-cuda.so.0", cuda.name)
    _runtime_symlink(build_dir / "libggml-cuda.so", "libggml-cuda.so.0")

    sonames = {
        llama.resolve(): "libllama.so.0",
        cuda.resolve(): "libggml-cuda.so.0",
    }
    monkeypatch.setattr(
        "scripts.build_llama_cpp._linux_shared_library_soname",
        lambda path: sonames[path],
    )

    _copy_linux_dependency_sos(llama, package_dir)

    assert sorted(path.name for path in package_dir.iterdir()) == [
        "libggml-cuda.so.0",
        "libllama.so.0",
    ]
