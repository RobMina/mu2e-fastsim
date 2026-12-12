"""Generic MCP wrapper: registers every function in each configured tool module's __all__ as an MCP tool.

The tool modules come from ``[tool.mcp-server] tool_modules`` in this directory's pyproject.toml. Type hints,
pydantic Field constraints and docstrings are the schema agents see. The scaffold is hependpoints.mcpserver; this
module names the server and its instructions.
"""
from __future__ import annotations

from pathlib import Path

from hependpoints import mcpserver as _mcpserver
from hependpoints.mcpserver import Transport  # noqa: F401

NAME = "Mu2e Fastsim MCP Server"
INSTRUCTIONS = (
    "Mu2e fast simulation (JAX, GPUs and CPUs) as tools. Call list_workflows to see the fast workflows (beam, "
    "tracker, CRV, mixing, calorimeter, trigger, the conversion-electron chain and the EdepAna / EventNtuple "
    "writers), describe_approximations for what each replaces in the stock simulation and the switches. "
    "run_design_point runs one stopping-target design, asynchronously, in float64 and float32, on CPU by default: "
    "it returns job handles at once; poll job_status (at most once a minute), then fetch_outputs, which returns "
    "the EdepAna file and the run_analysis call that scores it with the Mu2e analysis server's "
    "approx_ce_sensitivity. GPU work (device='gpu', run_crv_chain) is sized first and returns needs_approval: show "
    "the request to the user and repeat with allow_gpu=true only after they approve it."
)


def pyproject_toml() -> Path:
    return _mcpserver.pyproject_toml(__file__)


def configured_tool_module_names() -> list[str]:
    return _mcpserver.configured_tool_module_names(pyproject_toml())


def tool_functions():
    """(name, function) of every exported tool, in order."""
    return _mcpserver.tool_functions(configured_tool_module_names())


def create_server(*, host: str = "127.0.0.1", port: int = 8000):
    return _mcpserver.create_server(tool_functions(), NAME, INSTRUCTIONS, host=host, port=port)


def run_server(*, transport: Transport = "stdio", host: str = "127.0.0.1", port: int = 8000) -> None:
    _mcpserver.run_server(tool_functions(), NAME, INSTRUCTIONS, transport=transport, host=host, port=port)
