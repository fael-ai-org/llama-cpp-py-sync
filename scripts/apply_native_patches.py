"""Apply the pre-existing RPC transport extension; do not modify model implementations."""
import argparse
import os
import subprocess
from pathlib import Path


def apply(vendor_path: Path):
    patch = Path(__file__).resolve().parent.parent / "patches" / "rpc-stream.patch"
    # Git checkouts/archives may convert patch text to CRLF on Windows.
    # Keep inserted hunks and upstream context in one canonical line format.
    contents = patch.read_bytes().replace(b"\r\n", b"\n")
    source = (vendor_path / "ggml/src/ggml-rpc/ggml-rpc.cpp")
    if source.is_file() and "bool rpc_dispatcher::start(" in source.read_text(encoding="utf-8"):
        # Upstream made startup fallible. Keep its return value and avoid
        # registering an unstarted dispatcher or retaining its reserved name.
        contents = contents.replace(b"    void start(", b"    bool start(")
        contents = contents.replace(b"void rpc_dispatcher::start(", b"bool rpc_dispatcher::start(")
        contents = contents.replace(
            b"+    dispatcher->start(endpoint, sock);",
            b"+    if (!dispatcher->start(endpoint, sock)) {\n"
            b"+        std::lock_guard<std::mutex> lock(stream_mutex);\n"
            b"+        stream_names.erase(endpoint);\n"
            b"+        return nullptr;\n"
            b"+    }",
        )
    if source.is_file() and "            switch (cmd) {" in source.read_text(encoding="utf-8"):
        # New upstream typed-request dispatch catches malformed requests. Keep
        # the stream network restriction at that dispatch boundary.
        contents = contents.replace(b"         switch (cmd) {", b"             switch (cmd) {")
    # Upstream v1.2 tracks the socket side for RDMA. Callback streams
    # have no listening socket and bypass RDMA negotiation.
    transport = vendor_path / "ggml/src/ggml-rpc/transport.cpp"
    constructor = b"impl(sockfd_t fd, bool listen_side = false) : use_rdma(false), listen_side(listen_side), fd(fd) {}"
    if transport.is_file() and constructor in transport.read_bytes():
        contents = contents.replace(b"impl(sockfd_t fd) : use_rdma(false), fd(fd) {}", constructor)
        contents = contents.replace(
            b"use_rdma(false), fd((sockfd_t)-1), callbacks(callbacks)",
            b"use_rdma(false), listen_side(false), fd((sockfd_t)-1), callbacks(callbacks)",
        )
    _apply_patch_bytes(vendor_path, contents)


def _apply_patch_bytes(vendor_path: Path, contents: bytes):
    args = ["git", "-C", str(vendor_path), "apply", "--recount"]
    # An archive nested in another repository must not inherit that repository's
    # prefix: git apply otherwise reports success while skipping every hunk.
    environment = dict(os.environ, GIT_CEILING_DIRECTORIES=str(vendor_path.resolve().parent))
    if subprocess.run(args + ["--reverse", "--check", "-"], input=contents, capture_output=True, env=environment).returncode == 0:
        return
    # Keep failed forward checks visible in CI, including the exact conflicting
    # file and hunk. Only the expected negative reverse probe is quiet.
    subprocess.run(args + ["--check", "-"], input=contents, check=True, env=environment)
    subprocess.run(args + ["-"], input=contents, check=True, env=environment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor_path", type=Path)
    apply(parser.parse_args().vendor_path)
