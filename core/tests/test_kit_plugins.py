"""Kit task plugins (endpoints.plugins): discovery, an entry point replacing an in-tree plugin, and the schema, routes
and capabilities the kit takes from a plugin."""
from types import SimpleNamespace

import pytest

from mu2efastsim.endpoints import capabilities as C, parameters as PA, plugins


@pytest.fixture
def fake_plugins(monkeypatch):
    """Replace discovery by the given entry-point and in-tree modules; the cache is cleared before and after."""
    def install(entry=(), in_tree=()):
        monkeypatch.setattr(plugins, "_entry_point_modules", lambda: list(entry))
        monkeypatch.setattr(plugins, "_in_tree_modules", lambda: list(in_tree))
        plugins.by_task.cache_clear()
    yield install
    plugins.by_task.cache_clear()


def _plugin(name, *tasks, **attrs):
    return SimpleNamespace(__name__=name, KIT_TASKS=tasks, **attrs)


def test_an_entry_point_replaces_the_in_tree_plugin_of_its_task(fake_plugins):
    moved = _plugin("pkg.kit", "crv_design")
    old = _plugin("crvfastsim.design.kit_task", "crv_design", "crv_other")
    fake_plugins(entry=[moved], in_tree=[old])
    assert plugins.for_task("crv_design") is moved
    assert plugins.for_task("crv_other") is None          # the in-tree module is skipped whole, not task by task
    assert plugins.modules() == [moved]


def test_two_entry_points_for_one_task_are_refused(fake_plugins):
    fake_plugins(entry=[_plugin("a.kit", "toy"), _plugin("b.kit", "toy")])
    with pytest.raises(ValueError, match="toy"):
        plugins.by_task()


def test_schema_routes_and_capabilities_come_from_the_plugin(fake_plugins):
    def schema(task, names):
        return {"width": PA.number(0, 10, unit="mm", role="physics_design")}

    def describe(task, metrics, rules, set_status, rule):
        set_status(metrics, ["gain"], "conditional", "only with a swap")
        rules.append(rule({"width": [0.0]}, unavailable=["gain"], reason="no width, no gain"))

    toy = _plugin("toy.kit", "toy", parameter_schema=schema, describe_capabilities=describe,
                  routes=lambda task: [{"name": "shell", "requires": ["shell"]}])
    fake_plugins(entry=[toy])
    assert PA.validate("toy", {"width": 4}, ("width",)) == {"width": 4.0}
    with pytest.raises(ValueError, match="width"):
        PA.validate("toy", {"width": 11}, ("width",))
    d = C.describe_tasks({"toy": {"metrics": ("gain", "cost"), "params": ("width",)}}, None)["toy"]
    assert d["route_requirements"] == [{"name": "shell", "requires": ["shell"]}]
    assert d["metrics"]["gain"]["availability"] == "conditional" and d["metrics"]["cost"]["availability"] == "available"
    assert d["metric_rules"][-1]["unavailable"] == ["gain"]


def test_a_task_without_a_plugin_keeps_the_plain_route(fake_plugins):
    fake_plugins()
    assert C._routes("toy") == [{"name": "plain", "requires": []}]
    with pytest.raises(ValueError, match="no parameter schema"):
        PA.schema("toy", ("width",))


def test_crv_design_is_the_in_tree_plugin():
    pytest.importorskip("crvfastsim", reason="crv on PYTHONPATH")
    from mu2efastsim.endpoints import kit
    plugins.by_task.cache_clear()
    assert plugins.for_task("crv_design").__name__ == "crvfastsim.design.kit_task"
    assert "crv_design" in kit.TASKS
    assert {"crv_design"} <= kit.TABLE_TASKS & kit.DELEGATED_ONLY & kit.MOUNTED_BODIES
