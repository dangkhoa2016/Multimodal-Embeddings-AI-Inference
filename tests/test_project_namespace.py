"""Ensure public naming and deployment resources stay neutral and consistent."""

import subprocess
import tomllib
from pathlib import Path

from multimodal_embeddings_ai_inference.config import Settings

ROOT = Path(__file__).resolve().parents[1]
NAMESPACE = "multimodal_embeddings_ai_inference"
ENV_PREFIX = "VISION_EMBEDDINGS_"
PROJECT_SLUG = "multimodal-embeddings-ai-inference"


def test_distribution_import_namespace():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert project["project"]["name"] == PROJECT_SLUG
    assert (ROOT / "src" / NAMESPACE / "__init__.py").is_file()


def test_environment_prefix_and_configuration(monkeypatch):
    monkeypatch.setenv(ENV_PREFIX + "API_TOKEN", "test-token-for-public-release-000000")
    monkeypatch.setenv(ENV_PREFIX + "BACKEND", "mock")
    settings = Settings.from_env()
    assert settings.api_token == "test-token-for-public-release-000000"
    assert settings.backend == "mock"


def test_modal_names_and_dedicated_gpu_resources():
    app = (ROOT / "modal_app.py").read_text()
    models = (ROOT / "modal_models.py").read_text()
    assert 'modal.App(DEPLOY_CONFIG["VISION_EMBEDDINGS_MODAL_APP_NAME"])' in app
    assert f'"VISION_EMBEDDINGS_MODAL_APP_NAME": "{PROJECT_SLUG}"' in app
    assert "multimodal-embeddings-api" in app
    for gpu_class in ("QwenL40SGpu", "WeMML40SGpu"):
        assert f"class {gpu_class}:" in app
    for name in ("multimodal-embeddings-qwen-weights", "multimodal-embeddings-wemm-weights"):
        assert name in app and name in models
    assert "qwen_volume.read_only()" in app
    assert "wemm_volume.read_only()" in app
    assert "create_if_missing=False" in app
    assert "SharedL40SGpu" not in app


def test_tracked_sources_have_no_legacy_project_names():
    names = [
        item.decode()
        for item in subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0")
        if item
    ]
    forbidden = (
        "Compact" + "Faces-Vision-Embeddings-AI-Inference",
        "compact" + "faces_vision_embeddings_ai_inference",
    )
    for name in names:
        path = ROOT / name
        if not path.is_file():
            continue
        data = path.read_text(encoding="utf-8", errors="replace")
        for old in forbidden:
            assert old not in name and old not in data, (name, old)


def test_markdown_fences_fail_on_trailing_text_or_missing_closer(tmp_path):
    import runpy

    import pytest

    if not (ROOT / "README.md").exists():
        pytest.skip("README introduced in final source commit")
    validator = runpy.run_path(str(ROOT / "scripts" / "audit_release.py"))["markdown_fence_errors"]
    triple = chr(96) * 3
    example = tmp_path / "README.md"
    example.write_text("Intro\n\n" + triple + "bash\necho hello\n" + triple + " trailing\n")
    assert any("closing code fence" in issue for issue in validator(example))
    example.write_text("Intro\n\n" + triple + "bash\necho hello\n")
    assert any("unterminated" in issue for issue in validator(example))
    example.write_text("Intro\n\n" + triple + "bash\necho hello\n" + triple + "\nAfter\n")
    assert validator(example) == []


def test_bilingual_audit_allows_independent_paragraph_wrapping():
    """Bilingual docs may differ in line breaks while keeping structural parity."""
    import runpy

    import pytest

    if not (ROOT / "README.md").exists():
        pytest.skip("Bilingual README is added in the final source commit")
    signature = runpy.run_path(str(ROOT / "scripts" / "audit_release.py"))["markdown_structure"]
    english = ["# Usage", "", "A short explanation.", "", "| Name | Value |", "| --- | --- |"]
    vietnamese = [
        "# Hướng dẫn",
        "",
        "Một đoạn giải thích",
        "có thể xuống dòng khác nhau.",
        "",
        "| Tên | Giá trị |",
        "| --- | --- |",
    ]
    assert signature(english) == signature(vietnamese)
    assert signature(english) != signature(["## Wrong level", "| One | Two | Three |"])
    assert signature(english) != signature(["# Usage", "```bash", "echo hello", "```"])


def test_public_readmes_have_complete_code_fences():
    import runpy

    import pytest

    if not (ROOT / "README.md").exists():
        pytest.skip("README introduced in final source commit")
    validator = runpy.run_path(str(ROOT / "scripts" / "audit_release.py"))["markdown_fence_errors"]
    assert validator(ROOT / "README.md") == []
    assert validator(ROOT / "README.vi.md") == []


def test_deployment_config_accepts_explicit_environment_overrides(monkeypatch):
    import ast
    import os

    tree = ast.parse((ROOT / "modal_app.py").read_text())
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "DEPLOY_CONFIG"
    )
    choices = {
        "VISION_EMBEDDINGS_MODAL_ENVIRONMENT": "different-environment",
        "VISION_EMBEDDINGS_MODAL_APP_NAME": "another-app",
        "VISION_EMBEDDINGS_QWEN_VOLUME_NAME": "other-qwen",
        "VISION_EMBEDDINGS_WEMM_VOLUME_NAME": "other-wemm",
        "VISION_EMBEDDINGS_DB_SECRET_NAME": "custom-db",
        "VISION_EMBEDDINGS_REDIS_SECRET_NAME": "custom-redis",
        "VISION_EMBEDDINGS_API_SECRET_NAME": "custom-api",
        "VISION_EMBEDDINGS_MAX_ASYNC_JOBS_GLOBAL": "9",
        "VISION_EMBEDDINGS_MAX_ASYNC_JOBS_PER_CLIENT": "4",
        "VISION_EMBEDDINGS_GPU_TYPE": "A100",
        "VISION_EMBEDDINGS_GATEWAY_MAX_CONTAINERS": "2",
        "VISION_EMBEDDINGS_RATE_REDIS_NAMESPACE": "test-deployment:admission",
    }
    for key, value in choices.items():
        monkeypatch.setenv(key, value)
    scope = {"os": os}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), "<deploy-config>", "exec"), scope)
    assert {key: scope["DEPLOY_CONFIG"][key] for key in choices} == choices
