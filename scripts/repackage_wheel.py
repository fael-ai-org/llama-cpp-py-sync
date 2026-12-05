"""Correct release-version metadata without recompiling or altering native bytes."""
import argparse
import ast
import hashlib
import re
import shutil
import stat
import tempfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from wheel.wheelfile import WheelFile

try:
    from .auto_version import _version_from_upstream_tag, update_version_file
except ImportError:
    from auto_version import _version_from_upstream_tag, update_version_file


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return _stream_digest(stream)


def _stream_digest(stream) -> str:
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        value.update(block)
    return value.hexdigest()


def repackage(source: Path, output: Path, tag: str, upstream_sha: str, source_sha256: str) -> Path:
    version = _version_from_upstream_tag(tag)
    if (version is None or not re.fullmatch(r"[0-9a-f]{40}", upstream_sha)
            or not re.fullmatch(r"[0-9a-f]{64}", source_sha256)):
        raise ValueError("Exact release version, upstream commit and input SHA-256 are required")
    match = re.fullmatch(r"llama_cpp_py_sync-(\d+(?:\.\d+)*)-1cu128-py3-none-manylinux2014_x86_64.whl", source.name)
    if not match or source.is_symlink() or checksum(source) != source_sha256:
        raise ValueError("Input is not the pinned Linux CUDA wheel")
    previous_version = match[1]
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"llama_cpp_py_sync-{version}-1cu128-py3-none-manylinux2014_x86_64.whl"
    if target.exists():
        raise ValueError("Output wheel already exists")
    with tempfile.TemporaryDirectory(prefix="wheel-version-") as temporary:
        root = Path(temporary)
        tree = root / "extracted"
        with WheelFile(source) as archive:
            entries = archive.infolist()
            if len(entries) > 4096 or sum(info.file_size for info in entries) > 8 * 1024**3:
                raise ValueError("Input wheel exceeds packaging limits")
            names = set()
            for info in entries:
                name = PurePosixPath(info.filename)
                if (name.is_absolute() or ".." in name.parts or "\\" in info.filename
                        or ":" in info.filename or info.filename in names
                        or stat.S_ISLNK(info.external_attr >> 16)
                        or not info.filename.startswith(("llama_cpp_py_sync/", f"llama_cpp_py_sync-{previous_version}.dist-info/"))):
                    raise ValueError("Input wheel contains an unsafe or unexpected member")
                names.add(info.filename)
                if info.is_dir():
                    continue
                destination = tree.joinpath(*name.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as raw_file, destination.open("xb") as extracted:
                    shutil.copyfileobj(raw_file, extracted, 1024 * 1024)
                mode = (info.external_attr >> 16) & 0o777
                if mode:
                    destination.chmod(mode)
        info = tree / f"llama_cpp_py_sync-{previous_version}.dist-info"
        metadata = info / "METADATA"
        raw = metadata.read_bytes()
        headers = BytesParser().parsebytes(raw)
        if (headers.get_all("Version") != [previous_version]
                or headers.get("Name", "").replace("-", "_").lower() != "llama_cpp_py_sync"):
            raise ValueError("Input distribution metadata differs from its filename")
        version_file = tree / "llama_cpp_py_sync/_version.py"
        values = {node.targets[0].id: ast.literal_eval(node.value)
                  for node in ast.parse(version_file.read_text()).body
                  if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}
        commit = values.get("__llama_cpp_commit__", "")
        recorded_version = values.get("__version__", "")
        if (not re.fullmatch(r"\d+(?:\.\d+)*", recorded_version)
                or tuple(map(int, recorded_version.split("."))) != tuple(map(int, previous_version.split(".")))
                or not re.fullmatch(r"[0-9a-f]{7,40}", commit)
                or not upstream_sha.startswith(commit)):
            raise ValueError("Input wheel does not identify the selected upstream source")
        update_version_file(root / "metadata-project", version, upstream_sha, tag)
        version_file.write_bytes((root / "metadata-project/src/llama_cpp_py_sync/_version.py").read_bytes())
        raw, count = re.subn(rb"(?m)^Version: [^\r\n]+", b"Version: " + version.encode("ascii"), raw)
        if count != 1:
            raise ValueError("Input version metadata is ambiguous")
        metadata.write_bytes(raw)
        if previous_version != version:
            info.rename(tree / f"llama_cpp_py_sync-{version}.dist-info")
        with WheelFile(target, "w") as archive:
            archive.write_files(str(tree))
    if not target.is_file():
        raise ValueError("Repacked wheel has an unexpected version or platform")
    with ZipFile(source) as original, ZipFile(target) as repaired:
        old_payload = {name for name in original.namelist() if name.startswith("llama_cpp_py_sync/") and not name.endswith("/")}
        new_payload = {name for name in repaired.namelist() if name.startswith("llama_cpp_py_sync/") and not name.endswith("/")}
        if old_payload != new_payload:
            raise ValueError("Repackaging changed the package payload inventory")
        for name in sorted(old_payload - {"llama_cpp_py_sync/_version.py"}):
            with original.open(name) as old, repaired.open(name) as new:
                if _stream_digest(old) != _stream_digest(new):
                    raise ValueError("Repackaging changed a native library or other package payload")
    print(f"Verified unchanged native/package payload; repaired version to {version}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release-tag", required=True)
    parser.add_argument("--upstream-sha", required=True)
    parser.add_argument("--source-sha256", required=True)
    args = parser.parse_args()
    print(repackage(args.source, args.output, args.release_tag, args.upstream_sha, args.source_sha256))


if __name__ == "__main__":
    main()
