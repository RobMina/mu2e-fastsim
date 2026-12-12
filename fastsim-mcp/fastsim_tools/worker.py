"""The detached point worker: submits a design point's jobs, streams their inputs, tracks them and fetches outputs.

A design point must not depend on the MCP client staying connected: the kit streams the Mu2e-internal inputs into a
running job from the process that holds the kit, and the job gives up after its input wait. So the server starts
one worker per point in its own session (``python -m fastsim_tools.worker --state-dir DIR --point NAME``), and the
worker does everything that needs a live kit:

  1. ``kit.submit`` of every job (idempotent per handle: a restarted worker gets the same jobs back);
  2. ``kit.status`` of every job still in the queue every ``poll`` seconds, which keeps the kit's streaming going;
  3. ``kit.results`` of every job that completes, so the outputs are on the kit host without a client;
  4. a heartbeat file (``mcp_workers/<name>.json``) after each round, read by job_status and fetch_outputs.

It holds ``mcp_workers/<name>.lock`` (flock) for its lifetime, so there is at most one worker per point; a second
one exits at once. It ends when every job is terminal and fetched, or after ``max_hours``. The server respawns a
worker that died before the point was done (``Backend.track``). The worker itself is hependpoints.pointworker; this
module runs it on fastsim_tools.backend.Backend, with the poll interval and lifetime from
$FASTSIM_MCP_WORKER_POLL_S (30 s) and $FASTSIM_MCP_WORKER_MAX_H (48 h). The first backend error ends the point
(``max_errors=1``), so a refused submit reaches run_design_point at once.
"""
from __future__ import annotations

from typing import Optional

from hependpoints.pointworker import (TERMINAL, done, heartbeat_path, lock_path, run, try_lock,  # noqa: F401
                                      write_json)
from hependpoints import pointworker as _pointworker

POLL_VAR, MAX_HOURS_VAR = "FASTSIM_MCP_WORKER_POLL_S", "FASTSIM_MCP_WORKER_MAX_H"


def _backend(state_dir: str):
    from .backend import Backend
    return Backend(state_dir=state_dir, detached=False)


def main(argv: Optional[list] = None) -> int:
    return _pointworker.main(argv, _backend, prog="python -m fastsim_tools.worker",
                             description=__doc__.split("\n")[0], poll_var=POLL_VAR, max_hours_var=MAX_HOURS_VAR,
                             max_errors=1)   # a backend error ends the point at once: run_design_point reports it


if __name__ == "__main__":
    raise SystemExit(main())
