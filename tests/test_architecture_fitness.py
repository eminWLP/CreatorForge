"""Architecture Fitness Tests protecting Hexagonal boundaries and license invariants forever."""

from __future__ import annotations

import ast
from pathlib import Path

from creatorforge.config import ModelRegistry
from creatorforge.plugins.registry import PluginRegistry

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "creatorforge"


def _imported_modules(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
    return mods


def test_ports_never_import_concrete_adapters() -> None:
    forbidden_prefixes = (
        "creatorforge.llm",
        "creatorforge.media",
        "creatorforge.research",
        "creatorforge.youtube",
        "creatorforge.bridge",
    )
    for py_file in (SRC / "ports").glob("*.py"):
        for mod in _imported_modules(py_file):
            assert not mod.startswith(forbidden_prefixes), f"{py_file.name} illegally imports {mod}"


def test_orchestrator_depends_only_on_ports_not_concrete_clients() -> None:
    orch_file = SRC / "pipeline" / "orchestrator.py"
    forbidden = (
        "creatorforge.llm.ollama_client",
        "creatorforge.media.comfyui",
        "creatorforge.youtube.client",
        "creatorforge.bridge.lab_client",
    )
    for mod in _imported_modules(orch_file):
        assert mod not in forbidden, f"orchestrator.py illegally imports concrete adapter {mod}"


def test_all_registered_models_have_explicit_licenses_and_tiers() -> None:
    registry = ModelRegistry.from_yaml(ROOT / "config" / "model_registry.yaml")
    models = registry.list_all()
    assert len(models) >= 7
    for m in models:
        assert m.license.strip() != ""
        assert 1 <= m.capability_tier <= 10


def test_all_active_plugins_resolve_cleanly() -> None:
    reg = PluginRegistry.build_default(ROOT / "config" / "plugins.yaml")
    for domain in reg.config.active_plugins:
        assert reg.resolve(domain) is not None
