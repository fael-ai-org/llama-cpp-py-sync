from fnmatch import fnmatch
from pathlib import Path

WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "build.yml"


def test_intel_vulkan_smoke_configures_installed_driver_before_registration():
    import ast
    from textwrap import dedent

    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  build-macos-x86_64-vulkan:", 1)[1].split("  build-windows-x64:", 1)[0]
    step = job.split("- name: Smoke test installed wheel", 1)[1].split("- name: Attest final wheel", 1)[0]
    assert 'GGML_VK_VISIBLE_DEVICES=""' in step
    script = dedent(step.split("<<'PY'\n", 1)[1].rsplit("\n          PY", 1)[0])
    ast.parse(script)
    assert 'icd = package / "MoltenVK_icd.json"' in script
    assert script.index('os.environ["VK_DRIVER_FILES"] = str(icd)') < script.index("get_lib()")
    assert script.index('os.environ["VK_ICD_FILENAMES"] = str(icd)') < script.index("get_lib()")
    assert script.index("get_mtmd_lib()") < script.index("ctypes.CDLL(str(library))")
    assert "assert register()" in script


def test_manual_engineering_build_is_pinned_and_artifact_only():
    check = WORKFLOW.read_text().split("  validate-bindings:", 1)[0]
    assert 'if [ "${BUILD_TARGET}" = "repackage-only" ] && [ -z "${RELEASE_TAG_INPUT}" ]' in check
    assert 'if [ -n "${RELEASE_TAG}" ]; then\n            echo "publish_release=true"' in check
    assert 'echo "publish_release=false"' in check
    assert "UPSTREAM_SHA=$(jq -er '.last_sync_sha" in check
    sync = (WORKFLOW.parent / "sync.yml").read_text()
    assert 'git merge-base --is-ancestor "$UPSTREAM_SHA" "$LAST_SHA"' in sync


def test_build_resolves_lightweight_and_annotated_tags_to_commits(tmp_path):
    import os
    import re
    import shutil
    import subprocess

    git = shutil.which("git")
    bash = str(Path(git).parents[1] / "bin/bash.exe") if os.name == "nt" else shutil.which("bash")
    assert git and bash and Path(bash).is_file(), "Git and Bash required for workflow regression"
    subprocess.run([git, "init", str(tmp_path)], check=True, capture_output=True)
    subprocess.run([git, "-C", str(tmp_path), "-c", "user.name=Test", "-c",
                    "user.email=test@example.invalid", "commit", "--allow-empty", "-m", "fixture"],
                   check=True, capture_output=True)
    sha = subprocess.check_output([git, "-C", str(tmp_path), "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([git, "-C", str(tmp_path), "tag", "lightweight"], check=True)
    subprocess.run([git, "-C", str(tmp_path), "-c", "user.name=Test", "-c",
                    "user.email=test@example.invalid", "tag", "-a", "annotated", "-m", "fixture"], check=True)
    workflow = WORKFLOW.read_text(encoding="utf-8")
    for variable in ("UPSTREAM_TAG", "BASE_TAG", "LATEST_UPSTREAM_TAG"):
        line = next(line for line in workflow.splitlines()
                    if "git ls-remote --tags" in line and '"refs/tags/${' + variable + '}"' in line)
        command = re.search(r"=\$\((.*)\)$", line).group(1)
        command = command.replace("${{ env.LLAMA_CPP_REPO }}", '"' + tmp_path.as_posix() + '"')
        for tag in ("lightweight", "annotated"):
            output = subprocess.check_output([bash, "-o", "pipefail", "-c", command],
                                             env={**os.environ, variable: tag}, text=True)
            assert output.strip() == sha


def test_manual_build_targets_are_selectable_and_publishable():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    targets = [
        "linux-x86_64-cpu",
        "linux-x86_64-cuda",
        "linux-x86_64-vulkan",
        "macos-arm64-metal",
        "macos-arm64-vulkan",
        "macos-x86_64-cpu",
        "macos-x86_64-vulkan",
        "windows-x64-cpu",
        "windows-x64-cuda",
        "windows-x64-vulkan",
    ]

    assert "build_target:" in workflow
    assert "release_tag:" in workflow
    for target in targets:
        assert f"- {target}" in workflow
        assert f"build_target == '{target}'" in workflow

    assert "tag_name: ${{ needs.check-upstream.outputs.release_tag }}" in workflow
    assert "overwrite_files: true" in workflow
    assert "if: always() && !failure() && !cancelled()" in workflow


def test_all_workflows_distribute_through_github_only():
    for path in WORKFLOW.parent.glob("*.yml"):
        content = path.read_text(encoding="utf-8").lower()
        for forbidden in ("pypi", "twine", "pypa/gh-action-pypi-publish", "uv publish"):
            assert forbidden not in content, f"{path.name} contains {forbidden}"

    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert "draft: true" in workflow
    assert "make_latest: false" in workflow
    assert "name: Download all wheels" in workflow
    assert "pattern: wheel-*" in workflow


def test_release_assets_exclude_ci_test_signing_files():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    release_section = workflow.split("- name: Create Release", 1)[1].split(
        "\n  attest-signed-release:", 1
    )[0]
    pattern = next(
        line.strip()[len("files: "):]
        for line in release_section.splitlines()
        if line.strip().startswith("files: ")
    )
    for variant in ("cpu", "cu128", "vulkan", "metal"):
        assert fnmatch(f"dist/llama_cpp_py_sync-0.11227-1{variant}-py3-none-platform.whl", pattern)
    for name in (
        "LLaMA-Linux-CPU-Test-Signing.asc",
        "LLaMA-Linux-CUDA-Test-Signing.asc",
        "LLaMA-Linux-Vulkan-Test-Signing.asc",
        "llama_cpp_py_sync-0.11227-1cpu-py3-none-manylinux2014_x86_64.whl.asc",
        "SHA256SUMS-linux-x86_64-cpu",
        "SHA256SUMS.asc",
    ):
        assert not fnmatch(f"dist/{name}", pattern)


def test_linux_jobs_build_and_attest_without_test_signing():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert not (WORKFLOW.parents[2] / "scripts" / "sign_linux_artifacts.py").exists()
    for job in ("build-linux-x86_64", "build-linux-x86_64-cuda", "build-linux-x86_64-vulkan"):
        section = workflow.split(f"  {job}:\n", 1)[1].split("\n  build-", 1)[0]
        assert "sign_linux_artifacts" not in section
        assert "gnupg" not in section
        assert "SHA256SUMS" not in section
        assert "Test-Signing" not in section
        assert "Smoke test installed wheel" in section
        assert "uses: actions/attest@v4" in section
        assert "subject-path: dist/*.whl" in section
