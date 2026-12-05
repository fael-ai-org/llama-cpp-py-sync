import ast
from zipfile import ZipFile

import pytest
from wheel.wheelfile import WheelFile

from scripts.repackage_wheel import checksum, repackage


SHA = "1579b02545274244eb159d204218d8dfab37baf0"


def fixture_wheel(tmp_path, commit=SHA[:8], recorded_version="2026.12.5.1"):
    version = "2026.12.5.1"
    source = tmp_path / f"llama_cpp_py_sync-{version}-1cu128-py3-none-manylinux2014_x86_64.whl"
    info = f"llama_cpp_py_sync-{version}.dist-info"
    with WheelFile(source, "w") as archive:
        archive.writestr("llama_cpp_py_sync/libggml-cuda.so.1", b"native-code-unchanged")
        archive.writestr("llama_cpp_py_sync/libcublas.so.12", b"vendor-code-unchanged")
        archive.writestr("llama_cpp_py_sync/THIRD_PARTY_NOTICES.txt", b"license-notice-unchanged")
        archive.writestr("llama_cpp_py_sync/_version.py", f'__version__ = "{recorded_version}"\n__llama_cpp_commit__ = "{commit}"\n')
        archive.writestr(info + "/METADATA", f"Metadata-Version: 2.1\nName: llama-cpp-py-sync\nVersion: {version}\n")
        archive.writestr(info + "/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: false\nBuild: 1cu128\nTag: py3-none-manylinux2014_x86_64\n")
    return source


@pytest.mark.parametrize("recorded_version", ["2026.12.5.1", "2026.12.05.1"])
def test_repackaging_repairs_metadata_preserves_payload_and_regenerates_record(tmp_path, recorded_version):
    source = fixture_wheel(tmp_path, recorded_version=recorded_version)
    original_hash = checksum(source)
    output = repackage(source, tmp_path / "dist", "v1.1.1", SHA, original_hash)
    assert output.name == "llama_cpp_py_sync-1.1.1-1cu128-py3-none-manylinux2014_x86_64.whl"
    assert checksum(source) == original_hash
    with ZipFile(source) as old, WheelFile(output) as new:
        for name in ("libggml-cuda.so.1", "libcublas.so.12", "THIRD_PARTY_NOTICES.txt"):
            name = "llama_cpp_py_sync/" + name
            assert new.read(name) == old.read(name)
        for name in new.namelist():
            new.read(name)  # WheelFile verifies every hash in the regenerated RECORD.
        assert b"Version: 1.1.1\n" in new.read("llama_cpp_py_sync-1.1.1.dist-info/METADATA")
        values = {node.targets[0].id: ast.literal_eval(node.value)
                  for node in ast.parse(new.read("llama_cpp_py_sync/_version.py")).body
                  if isinstance(node, ast.Assign)}
        assert values == {"__version__": "1.1.1", "__llama_cpp_commit__": SHA, "__llama_cpp_tag__": "v1.1.1"}


@pytest.mark.parametrize("failure", ["digest", "commit", "version", "existing-output"])
def test_repackaging_rejects_mismatched_or_existing_inputs(tmp_path, failure):
    source = fixture_wheel(tmp_path, commit="0" * 8 if failure == "commit" else SHA[:8])
    output = tmp_path / "dist"
    if failure == "existing-output":
        output.mkdir()
        (output / "llama_cpp_py_sync-1.1.1-1cu128-py3-none-manylinux2014_x86_64.whl").touch()
    with pytest.raises(ValueError):
        repackage(source, output, "bad-tag" if failure == "version" else "v1.1.1", SHA,
                  "0" * 64 if failure == "digest" else checksum(source))
