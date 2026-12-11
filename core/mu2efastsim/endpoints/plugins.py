"""Kit task plugins: kit tasks that live in packages outside mu2efastsim.

A plugin is a module that adds tasks to fastsimkit. It is found through the entry-point group ``mu2efastsim.kit_tasks``
(an installed package declares ``[project.entry-points."mu2efastsim.kit_tasks"] <name> = "<package.module>"``) or, for
plugins still in this repository, through IN_TREE (imported when importable, as the umbrella's packages are put on
PYTHONPATH rather than installed). A plugin from an entry point replaces an in-tree plugin that registers the same
task, so a task can move to its own package without the kit noticing.

The module provides:

``KIT_TASKS``
    the names of the tasks it registers (tuple of str).
``register(tasks, task_cls, resources_cls, delegates=None, mounted=None)``
    adds them to the kit's TASKS (``Task`` and ``Resources`` instances) and their endpoint delegates to ``delegates``;
    ``mounted`` holds the kit's shell blocks for a mounted (EAF) body: ``{"code_pin", "tables"}``.
``KIT_FLAGS``
    optional {task: flags}: ``"tables"`` (the job stages Mu2e-internal tables, so a cleanup record is required),
    ``"delegated_only"`` (only an endpoint delegate renders its job), ``"mounted_body"`` (its Task.body runs on an
    endpoint that mounts FNAL storage).
``parameter_schema(task, names)``
    {param: parameters.Parameter} for every name in ``names``.
``routes(task)``
    optional: the endpoint routes, as capabilities._routes returns them (default: a plain body).
``describe_capabilities(task, metrics, rules, set_status, rule)``
    optional: marks metrics conditional or unavailable (``set_status(metrics, names, status, reason)``) and appends
    metric rules (``rule(when, unavailable=..., conditional=..., reason=...)``).
"""
from __future__ import annotations

import functools
import importlib
from importlib import metadata
from types import ModuleType
from typing import Dict, Optional

GROUP = "mu2efastsim.kit_tasks"

# Plugins still in this repository, imported when their package is importable. crv_design stays here until it moves
# to its own package, which then registers it through GROUP.
IN_TREE = ("crvfastsim.design.kit_task",)


def _entry_point_modules():
    try:
        eps = metadata.entry_points(group=GROUP)
    except TypeError:                       # Python < 3.10
        eps = metadata.entry_points().get(GROUP, ())
    return [ep.load() for ep in sorted(eps, key=lambda ep: ep.name)]


def _in_tree_modules():
    out = []
    for name in IN_TREE:
        try:
            out.append(importlib.import_module(name))
        except ImportError:
            pass
    return out


@functools.lru_cache(maxsize=None)
def by_task() -> Dict[str, ModuleType]:
    """{task: plugin module}; an entry-point plugin replaces an in-tree plugin of the same task."""
    out: Dict[str, ModuleType] = {}
    for module in _entry_point_modules():
        for task in module.KIT_TASKS:
            if task in out and out[task] is not module:
                raise ValueError(f"fastsimkit: task {task!r} registered by both {out[task].__name__} and "
                                 f"{module.__name__} (entry points {GROUP!r})")
            out[task] = module
    for module in _in_tree_modules():
        if any(task in out for task in module.KIT_TASKS):
            continue                        # moved: its package registers it
        for task in module.KIT_TASKS:
            out[task] = module
    return out


def modules():
    """The plugin modules, each once, in first-task order."""
    seen = []
    for module in by_task().values():
        if module not in seen:
            seen.append(module)
    return seen


def for_task(task: str) -> Optional[ModuleType]:
    return by_task().get(task)
