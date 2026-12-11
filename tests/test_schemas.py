"""Tool schemas: names, annotations, ranges, and compatibility with Gemini-based MCP clients."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from trellis2_colab_mcp.server import mcp

EXPECTED = {
    "trellis2_prepare_image",
    "trellis2_start_session",
    "trellis2_generate",
    "trellis2_status",
    "trellis2_stop_session",
}


@pytest.fixture(scope="module")
def tools() -> dict[str, Any]:
    return {t.name: t for t in asyncio.run(mcp.list_tools())}


def _walk(node: Any, path: str = "$"):
    if isinstance(node, dict):
        yield path, node
        for key, value in node.items():
            yield from _walk(value, f"{path}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _walk(value, f"{path}[{i}]")


def _types(node: dict[str, Any]) -> set[str]:
    found: set[str] = set()
    t = node.get("type")
    if isinstance(t, str):
        found.add(t)
    elif isinstance(t, list):
        found.update(t)
    for alt in node.get("anyOf", []) + node.get("oneOf", []):
        if isinstance(alt, dict) and isinstance(alt.get("type"), str):
            found.add(alt["type"])
    return found


def test_exactly_five_tools(tools: dict[str, Any]) -> None:
    assert set(tools) == EXPECTED


@pytest.mark.parametrize("kind", ["inputSchema", "outputSchema"])
def test_no_integer_enums_anywhere(tools: dict[str, Any], kind: str) -> None:
    for name, tool in tools.items():
        schema = getattr(tool, kind)
        assert schema, f"{name} has no {kind}"
        for path, node in _walk(schema):
            if "integer" in _types(node) or "number" in _types(node):
                assert "enum" not in node and "const" not in node, f"{name} {kind} {path} has a numeric enum"
            if "enum" in node:
                assert all(isinstance(v, str) for v in node["enum"]), f"{name} {kind} {path}: non-string enum"


@pytest.mark.parametrize("kind", ["inputSchema", "outputSchema"])
def test_schemas_are_flat(tools: dict[str, Any], kind: str) -> None:
    for name, tool in tools.items():
        text = json.dumps(getattr(tool, kind))
        assert "$ref" not in text and "$defs" not in text, f"{name} {kind} uses $ref/$defs"


def test_integer_ranges(tools: dict[str, Any]) -> None:
    start = tools["trellis2_start_session"].inputSchema["properties"]
    assert start["idle_timeout_minutes"]["minimum"] == 5
    assert start["idle_timeout_minutes"]["maximum"] == 60
    assert start["idle_timeout_minutes"]["default"] == 20
    assert start["gpu_type"]["type"] == "string" and start["gpu_type"]["default"] == "L4"

    gen = tools["trellis2_generate"].inputSchema
    props = gen["properties"]
    assert (props["texture_size"]["minimum"], props["texture_size"]["maximum"], props["texture_size"]["default"]) == (512, 4096, 2048)
    assert (props["target_faces"]["minimum"], props["target_faces"]["maximum"], props["target_faces"]["default"]) == (5000, 1_000_000, 120_000)
    assert set(gen["required"]) == {"session_id", "image_path", "output_path"}
    assert props["overwrite"]["default"] is False and props["keep_prepared_image"]["default"] is True


def test_annotations(tools: dict[str, Any]) -> None:
    for tool in tools.values():
        ann = tool.annotations
        assert ann is not None and ann.title
        assert ann.readOnlyHint is not None and ann.destructiveHint is not None
        assert ann.idempotentHint is not None and ann.openWorldHint is not None
        assert tool.description and len(tool.description) > 80
    assert tools["trellis2_status"].annotations.readOnlyHint is True
    assert tools["trellis2_stop_session"].annotations.destructiveHint is True
    assert tools["trellis2_prepare_image"].annotations.destructiveHint is False


@pytest.mark.parametrize(
    ("tool", "args", "field"),
    [
        ("trellis2_start_session", {"idle_timeout_minutes": 4}, "idle_timeout_minutes"),
        ("trellis2_start_session", {"idle_timeout_minutes": 61}, "idle_timeout_minutes"),
        ("trellis2_generate", {"session_id": "s", "image_path": "/a.png", "output_path": "/a.glb", "texture_size": 256}, "texture_size"),
        ("trellis2_generate", {"session_id": "s", "image_path": "/a.png", "output_path": "/a.glb", "target_faces": 10}, "target_faces"),
        ("trellis2_generate", {"session_id": "s", "image_path": "/a.png"}, "output_path"),
    ],
)
def test_server_side_validation_returns_structured_error(tool: str, args: dict[str, Any], field: str) -> None:
    result = asyncio.run(mcp.call_tool(tool, args))
    assert result.isError is True
    body = json.loads(result.content[0].text)
    assert body["error"]["code"] == "invalid_arguments"
    assert field in body["error"]["message"]
    assert body["error"]["next_action"]
