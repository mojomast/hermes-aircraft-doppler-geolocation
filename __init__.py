"""Hermes SDK entrypoint for the Doppler skill and tools."""

import sys
from pathlib import Path

from hermes_sdk import Plugin, ToolCall

_ROOT = Path(__file__).resolve().parent

if __package__:
    from .dopplergeo import hermes_adapter as _sdk
    from .dopplergeo import tools as _tools
else:  # Tests also load this file directly, without a parent package.
    if str(_ROOT) not in sys.path:
        sys.path.append(str(_ROOT))
    from dopplergeo import hermes_adapter as _sdk
    from dopplergeo import tools as _tools

plugin = Plugin()
_sdk.register_skills(plugin, _ROOT)
_specs = {spec["name"]: spec for spec in _tools.tool_specs()}


@plugin.tool(
    toolset="aircraft-doppler-geolocation",
    summary=_specs["doppler_detect"]["description"],
)
@_sdk.describe("doppler_detect", _specs["doppler_detect"]["schema"])
def doppler_detect(ctx: ToolCall, params) -> str:
    return _sdk.call_handler(_tools.detect_tool, ctx, params)


@plugin.tool(
    toolset="aircraft-doppler-geolocation",
    summary=_specs["doppler_locate"]["description"],
)
@_sdk.describe("doppler_locate", _specs["doppler_locate"]["schema"])
def doppler_locate(ctx: ToolCall, params) -> str:
    return _sdk.call_handler(_tools.locate_tool, ctx, params)
