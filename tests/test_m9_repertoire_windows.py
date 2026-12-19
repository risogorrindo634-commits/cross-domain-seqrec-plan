"""01 §3、§8、§9：五窗单任务复听从准备端投影到无标签双期推理。"""

from dataclasses import replace

import pytest

from launcher import core
from model.errors import ModelError
from model.repertoire_layout import check_forecast, check_repertoire, check_windows
from panel_io.meta import PanelMeta
from panel_io.repertoire import TASKS, TRAIN_ENDS, WINDOWS
from rsi import schema, space
from test_m9_development_views import TASK, make_views, projection


ENDS = (11, 13, 15, 17, 19)
ANCHORS = ("A01", "R13", "R15", "R17", "A02")


def meta(name, end):
    return PanelMeta.from_json(projection(name, end), projected=True)


def usage(anchors=ANCHORS):
    rows = []
    for name, end in zip(anchors, ENDS, strict=True):
        source = dict(dataset="yambda_5b", panel=f"yambda_5b/{name}")
        rows.append(dict(source, use="norm_stats", reads="features", cutoff=end))
        rows.append(dict(source, use="finetune", reads="labels:drop_50", cutoff=end + 4, split="train"))
    return rows


def test_five_window_single_task_through_launcher(tmp_path):
    """只使用合成准备端给出的训练视图、推理视图和名单摘要。"""
    for dependency in ("torch", "safetensors", "pyarrow"):
        pytest.importorskip(dependency)
    base = tmp_path.resolve()
    settings = make_views(base)
    views = settings["views"]
    params = space.variant(space.vq_reference(), list(ENDS), 1, False)
    params["train"].update(epochs=1, batch_size=64)
    recipe = base / "single.json"
    schema.save(recipe, params)
    key = base / "key"
    key.write_bytes(b"f" * 32)
    key.chmod(0o600)
    common = dict(key=key, task=TASK, registry=base / "registry", extra_args=["--quiet"])
    fit = core.LaunchRequest(role="train", panels=[views / a for a in ANCHORS], out=base / "fit",
                             recipe=recipe, seed=17, **common)
    log = core.launch(fit)
    assert log["exit_code"] == 0
    assert log["self_report"] == dict(checked=True, undeclared=[], not_mounted=[])
    report = schema.read(fit.out / "train_report.json")
    expected = usage()
    assert len(report["data_usage"]) == len(expected)
    assert all(report["data_usage"].count(item) == 1 for item in expected)
    for row in settings["catalog"]["views"][-2:]:
        target = views / row["anchor"]
        pred = core.LaunchRequest(role="predict", panels=[target], model=fit.out,
                                  out=base / ("pred-" + row["anchor"]), **common)
        signed = core.launch(pred)
        assert signed["exit_code"] == 0
        assert not any(r["reads"].startswith("labels:") for r in signed["mounts"])
        assert signed["parents"][0]["record_sha256"] == core.record_digest(log)
        assert core.verify_access_log(pred.out, core.read_key(key), pred.registry) == signed
        forecast = schema.read(pred.out / "predict_report.json")
        assert forecast["model_latest_cutoff"] == 23
        assert forecast["eval_users"]["sha256"] == row["eval_users_sha256"]


@pytest.mark.parametrize(("name", "end"), [("J1", 23), ("W23", 23), ("A03", 27), ("J2", 27), ("W27", 27)])
def test_registered_aliases(name, end):
    # 面板别名可以逐窗选择，同一窗在特征和监督记录里必须完全一致。
    aliases = ("W11", "R13", "W15", "W17", "A02")
    panels = [meta(a, e) for a, e in zip(aliases, ENDS, strict=True)]
    check_windows(panels, tasks=(TASK,), train_ends=ENDS)
    check_forecast(meta(name, end), (TASK,), ENDS, usage(aliases)[::-1])


def test_wrong_inputs_and_roles():
    panels = [meta(a, e) for a, e in zip(ANCHORS, ENDS, strict=True)]
    assert WINDOWS == {**TRAIN_ENDS, "A02": 19}
    with pytest.raises(ModelError):
        check_repertoire(panels[3], "observed", "fine", "quality")
    with pytest.raises(ModelError):
        check_repertoire(panels[-1], "observed", "fine", "quality", role="inference")
    with pytest.raises(ModelError):
        check_repertoire(meta("J1", 23), "observed", "fine", "quality", role="train")
    with pytest.raises(ModelError):
        check_windows(panels, tasks=TASKS[:4], train_ends=ENDS)
    with pytest.raises(ModelError):
        check_windows(panels, tasks=(TASK,), train_ends=tuple(TRAIN_ENDS.values()))
    for invalid in (replace(panels[3], anchor="R15"), replace(panels[3], contract_version="0.4"),
                    replace(panels[3], fitted=()), replace(panels[3], dataset="other")):
        with pytest.raises(ModelError):
            check_windows([*panels[:3], invalid, panels[4]], tasks=(TASK,), train_ends=ENDS)


def test_forecast_requires_one_complete_source_per_window():
    rows = usage()
    target = meta("J1", 23)
    for bad in (rows[:-1], [*rows, rows[0]], [None, *rows[1:]]):
        with pytest.raises(ModelError):
            check_forecast(target, (TASK,), ENDS, bad)
    for change in (dict(panel="yambda_5b/W17"), dict(panel="yambda_5b/J1"), dict(dataset="other"),
                   dict(cutoff=20), dict(cutoff=21.0), dict(split="test"), dict(reads="labels:drop_75")):
        with pytest.raises(ModelError):
            check_forecast(target, (TASK,), ENDS, [*rows[:7], rows[7] | change, *rows[8:]])
    for invalid in (meta("A02", 19), meta("J2", 23), meta("W31", 31), replace(target, fitted=()),
                    replace(target, contract_version="0.4")):
        with pytest.raises(ModelError):
            check_forecast(invalid, (TASK,), ENDS, rows)
    with pytest.raises(ModelError):
        check_forecast(target, (TASK,), tuple(TRAIN_ENDS.values()), rows[:6])
