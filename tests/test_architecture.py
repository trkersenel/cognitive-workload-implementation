"""Enforces the dependency rules described in docs/architecture.md."""

import ast
import importlib

import pytest

from src.config import PROJECT_ROOT

SRC = PROJECT_ROOT / "src"
MODULES = sorted(path for path in SRC.rglob("*.py") if path.name != "__init__.py")

RESEARCH = ("contracts", "config", "data", "features", "models", "evaluation")
APPLICATION = ("src.eye_tracking", "src.visualization", "src.realtime", "src.main")
CAMERA_LIBRARIES = ("cv2", "mediapipe", "gazetimation")


def imported_names(path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def violations(path, forbidden) -> set[str]:
    return {
        name
        for name in imported_names(path)
        if any(name == item or name.startswith(f"{item}.") for item in forbidden)
    }


def test_modules_were_found():
    assert len(MODULES) >= 18


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(SRC)))
def test_module_imports_without_camera_libraries(path):
    importlib.import_module(".".join(path.relative_to(PROJECT_ROOT).with_suffix("").parts))


@pytest.mark.parametrize(
    "path",
    [p for p in SRC.rglob("*.py") if p.relative_to(SRC).parts[0].removesuffix(".py") in RESEARCH],
    ids=lambda p: str(p.relative_to(SRC)),
)
def test_research_code_does_not_depend_on_the_application(path):
    assert violations(path, APPLICATION + CAMERA_LIBRARIES) == set()


def test_realtime_logic_does_not_depend_on_camera_or_display():
    forbidden = ("src.eye_tracking", "src.visualization", *CAMERA_LIBRARIES)
    assert violations(SRC / "realtime.py", forbidden) == set()
