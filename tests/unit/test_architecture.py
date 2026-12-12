"""Structural rules enforced on the codebase."""

import ast
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel

from shopassist.agents.specs import SPECS
from shopassist.agents.tools.registry import ItemsArgs
from shopassist.agents.worker import build_worker
from shopassist.config import Settings
from tests.fakes.llm import ScriptedChatModel

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "shopassist"
BANNED_FILENAMES = {"utils.py", "helpers.py", "common.py", "misc.py", "base.py"}
PROTOCOL_HOME = SRC / "domain" / "ports.py"
# Who is asking comes from the request context, never from the model.
IDENTITY_ARGUMENTS = {"user_id", "thread_id", "cart_id", "sub", "config"}
TOOLS = [tool_def.tool for spec in SPECS.values() for tool_def in spec.tools]


def _source_files() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def _module_names() -> list[str]:
    names = []
    for path in _source_files():
        parts = path.relative_to(SRC.parent).with_suffix("").parts
        names.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return names


def test_no_banned_filenames() -> None:
    offenders = [p.relative_to(ROOT) for p in _source_files() if p.name in BANNED_FILENAMES]
    assert offenders == []


def test_no_abc_and_protocols_only_in_ports() -> None:
    offenders = []
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "abc":
                offenders.append(f"{path.relative_to(ROOT)}: imports from abc")
            if isinstance(node, ast.Attribute) and node.attr == "ABC":
                offenders.append(f"{path.relative_to(ROOT)}: uses abc.ABC")
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "typing"
                and any(alias.name == "Protocol" for alias in node.names)
                and path != PROTOCOL_HOME
            ):
                offenders.append(f"{path.relative_to(ROOT)}: Protocol outside domain/ports.py")
    assert offenders == []


def test_every_module_imports_without_network() -> None:
    script = (
        "import importlib, socket, sys\n"
        "def _blocked(*args, **kwargs):\n"
        "    raise RuntimeError('network access at import time')\n"
        "socket.socket.connect = _blocked\n"
        "socket.create_connection = _blocked\n"
        "for name in sys.argv[1:]:\n"
        "    importlib.import_module(name)\n"
    )
    result = subprocess.run(  # noqa: S603 - fixed interpreter and module names from this repo
        [sys.executable, "-c", script, *_module_names()],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _settings_env_names(model: type[BaseModel], prefix: str = "") -> set[str]:
    names: set[str] = set()
    for field_name, field in model.model_fields.items():
        annotation = field.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            names |= _settings_env_names(annotation, f"{prefix}{field_name.upper()}__")
        else:
            names.add(f"{prefix}{field_name.upper()}")
    return names


def _env_example_names() -> set[str]:
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    return {
        line.split("=", 1)[0].strip()
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    }


def test_env_example_matches_settings() -> None:
    assert _env_example_names() == _settings_env_names(Settings) | {"COMPOSE_PROJECT_NAME"}


def test_no_tool_lets_the_model_pass_an_identity() -> None:
    offenders = {
        tool.name: sorted(
            IDENTITY_ARGUMENTS & tool.tool_call_schema.model_json_schema()["properties"].keys()
        )
        for tool in TOOLS
    }
    assert {name: args for name, args in offenders.items() if args} == {}


def test_every_tool_returns_content_and_artifact() -> None:
    assert [t.name for t in TOOLS if t.response_format != "content_and_artifact"] == []


def test_every_gated_tool_runs_only_after_the_approval_gate() -> None:
    gated_specs = [s for s in SPECS.values() if any(t.requires_approval for t in s.tools)]
    assert {s.name for s in gated_specs} == {"cart"}
    for spec in gated_specs:
        model = ScriptedChatModel(replies=[])
        edges = build_worker(spec, model).get_graph().edges
        into_tools = {e.source for e in edges if e.target == "execute_tools"}
        assert into_tools == {"approval_gate"}, spec.name
        assert ("worker_llm", "approval_gate") in {(e.source, e.target) for e in edges}


def test_every_gated_tool_takes_items_the_shopper_can_review() -> None:
    gated = [t.tool for spec in SPECS.values() for t in spec.tools if t.requires_approval]
    assert sorted(tool.name for tool in gated) == ["add_to_cart", "reserve_items"]
    for tool in gated:
        assert isinstance(tool.args_schema, type)
        assert issubclass(tool.args_schema, ItemsArgs), tool.name
