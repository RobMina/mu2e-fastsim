"""Kit task plugins: kit tasks that live in packages outside mu2efastsim.

A plugin is a module that adds tasks to fastsimkit. It is found through the entry-point group ``mu2efastsim.kit_tasks``
(an installed package declares ``[project.entry-points."mu2efastsim.kit_tasks"] <name> = "<package.module>"``) or, for
plugins still in this repository, through IN_TREE (imported when importable, as the umbrella's packages are put on
PYTHONPATH rather than installed). A plugin from an entry point replaces an in-tree plugin that registers the same
task (the in-tree module is then skipped whole), so a task can move to its own package without the kit noticing.
The discovery is hependpoints.plugins.TaskPlugins; this module names the group, the in-tree plugins and the kit's
plugin contract. An in-tree plugin that is missing (its module or a parent package) is skipped; any other import
error of one is raised.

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

from types import ModuleType
from typing import Dict, List, Optional

from hependpoints.plugins import TaskPlugins

GROUP = "mu2efastsim.kit_tasks"

# Plugins kept in this repository, imported when their package is importable. None today: crv_design moved to
# mu2e-crv-design (crvdesign.kit.task), which registers it through GROUP.
IN_TREE = ()


def _entry_point_modules() -> List[ModuleType]:
    return TaskPlugins(GROUP).entry_point_modules()


def _in_tree_modules() -> List[ModuleType]:
    return TaskPlugins(GROUP, IN_TREE).in_tree_modules()


class _Plugins(TaskPlugins):
    """Discovery through this module's functions (read at each resolution, so tests can replace them)."""

    def entry_point_modules(self) -> List[ModuleType]:
        return _entry_point_modules()

    def in_tree_modules(self) -> List[ModuleType]:
        # An in-tree module with any task an entry point registers is skipped whole (moved), not task by task.
        taken = {task for module in _entry_point_modules() for task in module.KIT_TASKS}
        return [module for module in _in_tree_modules() if not taken.intersection(module.KIT_TASKS)]


_PLUGINS = _Plugins(GROUP, IN_TREE, label="fastsimkit")


def by_task() -> Dict[str, ModuleType]:
    """{task: plugin module}; an entry-point plugin replaces an in-tree plugin of the same task (resolved once)."""
    return _PLUGINS.by_task()


by_task.cache_clear = _PLUGINS.clear        # forget the resolved plugins (the next call discovers them again)


def modules() -> List[ModuleType]:
    """The plugin modules, each once, in first-task order."""
    return _PLUGINS.modules()


def for_task(task: str) -> Optional[ModuleType]:
    return _PLUGINS.for_task(task)
