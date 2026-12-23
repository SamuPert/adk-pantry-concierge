"""Black-box acceptance tests for adk-pantry-concierge (100% offline)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from google.adk.agents import LlmAgent, LoopAgent
from google.adk.apps import App

from pantry_concierge import app, build_app, root_agent

REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_env() -> dict[str, str]:
    """Return a copy of os.environ with live API key variables stripped."""
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env.pop("GOOGLE_API_KEY", None)
    return env


def test_public_package_exports_and_adk_structure() -> None:
    """Root package exposes ADK App, root LlmAgent, 2 sub-agents, plugins, and factory."""
    assert isinstance(app, App)
    assert app.name == "pantry_concierge"
    assert app.root_agent is root_agent
    assert isinstance(root_agent, LlmAgent)
    assert root_agent.name == "pantry_concierge"

    sub_agent_names = [agent.name for agent in root_agent.sub_agents]
    assert len(root_agent.sub_agents) == 3
    assert set(sub_agent_names) == {"meal_planner", "grocery_shopper", "budget_refiner"}
    by_name = {agent.name: agent for agent in root_agent.sub_agents}
    assert isinstance(by_name["meal_planner"], LlmAgent)
    assert isinstance(by_name["grocery_shopper"], LlmAgent)
    assert isinstance(by_name["budget_refiner"], LoopAgent)

    plugin_names = {plugin.name for plugin in app.plugins}
    assert len(app.plugins) >= 2
    assert {"concierge_observability", "concierge_guardrails"}.issubset(plugin_names)

    fresh_app = build_app()
    assert isinstance(fresh_app, App)
    assert fresh_app is not app
    assert fresh_app.root_agent is not root_agent
    assert {a.name for a in fresh_app.root_agent.sub_agents} == {
        "meal_planner",
        "grocery_shopper",
        "budget_refiner",
    }


def test_cli_demo_end_to_end_offline() -> None:
    """CLI --demo completes multi-turn workflow and emits OTel span summary offline."""
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pantry_concierge.cli", "--demo"],
        cwd=REPO_ROOT,
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"Demo failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )

    combined = f"{result.stdout}\n{result.stderr}"

    # Multi-turn workflow milestones (preferences, pantry, allergen guardrail, shopping, recall)
    assert "Turn 1" in result.stdout
    assert "Turn 2" in result.stdout
    assert "Turn 3" in result.stdout
    assert "Turn 4" in result.stdout
    assert "demo-session-1" in result.stdout
    assert "demo-session-2" in result.stdout
    assert "vegan" in result.stdout.lower()
    assert "peanut" in result.stdout.lower()
    assert "shopping list" in result.stdout.lower()
    assert "within_budget=True" in result.stdout

    # OpenTelemetry span summary covering coordinator, both sub-agents, delegation, and guardrail
    assert "Captured OpenTelemetry Spans" in result.stdout
    for expected_span in (
        "concierge.agent.pantry_concierge",
        "concierge.agent.meal_planner",
        "concierge.agent.grocery_shopper",
        "concierge.tool.update_user_preferences",
        "concierge.tool.update_pantry_item",
        "concierge.tool.transfer_to_agent",
        "concierge.tool.search_recipes",
        "concierge.tool.save_meal_plan",
        "concierge.tool.build_shopping_list",
    ):
        assert expected_span in result.stdout, f"Missing expected span: {expected_span}"

    # Allergen guardrail visibly blocked the peanut recipe attempt before the safe fallback
    assert "concierge.tool.save_meal_plan" in combined
    assert "status=error" in result.stdout
    assert "status=ok" in result.stdout


def test_cli_live_mode_requires_gemini_api_key() -> None:
    """Live CLI mode without GEMINI_API_KEY exits non-zero with an actionable message."""
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pantry_concierge.cli", "--prompt", "Plan dinner"],
        cwd=REPO_ROOT,
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode != 0
    combined = f"{result.stdout}\n{result.stderr}"
    assert "GEMINI_API_KEY" in combined
    assert "--demo" in combined


@pytest.mark.parametrize(
    "relative_path",
    [
        "pyproject.toml",
        "uv.lock",
        ".env.example",
        "Dockerfile",
        "docker-compose.yml",
        ".github/workflows/ci.yml",
        ".github/workflows/cd.yml",
        "infra/terraform/main.tf",
        "infra/terraform/variables.tf",
        "infra/terraform/outputs.tf",
        "infra/terraform/versions.tf",
        "evals/concierge.evalset.json",
        "evals/test_config.json",
        "pantry_concierge/agent.json",
        "README.md",
    ],
)
def test_required_infrastructure_files_exist(relative_path: str) -> None:
    """All required project, CI/CD, container, and documentation files exist and are non-empty."""
    target = REPO_ROOT / relative_path
    assert target.is_file(), f"Missing required file: {relative_path}"
    assert target.stat().st_size > 0, f"Required file is empty: {relative_path}"


def test_infrastructure_files_validity() -> None:
    """Key project configuration files contain expected operational contracts."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["name"] == "adk-pantry-concierge"
    assert ">=3.11" in project["requires-python"]
    assert any(dep.startswith("google-adk") for dep in project["dependencies"])
    assert "ruff" in pyproject["tool"]
    assert "pytest" in pyproject["tool"]

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=\n" in env_example

    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "uv sync --frozen" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "EXPOSE 8080" in dockerfile
    assert re.search(r"^USER\s+\S+", dockerfile, re.MULTILINE)
    assert "pantry_concierge.server:app" in dockerfile

    ci_yml = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    for expected_step in (
        "uv sync --frozen",
        "ruff check",
        "ruff format --check",
        "mypy pantry_concierge",
        "pytest",
        "pantry_concierge.cli --demo",
        "terraform validate",
    ):
        assert expected_step in ci_yml, f"CI workflow missing step: {expected_step}"

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "```mermaid" in readme
    assert "pantry_concierge.cli --demo" in readme
