"""`meta.json` 的读入。这一层只管"读得进来"，跨字段的一致性在 validate 那边。"""

from __future__ import annotations

import json

import pytest

from panel_io.meta import MetaError, PanelMeta
from panel_io.synth import SynthConfig, make_panel


@pytest.fixture
def meta_json() -> dict:
    return make_panel(SynthConfig(seed=1)).meta_json


def test_round_trip(meta_json: dict) -> None:
    meta = PanelMeta.from_json(json.loads(json.dumps(meta_json)))
    assert meta.panel_id == "synth/A00"
    assert meta.anchor_period == meta.feature_end
    assert meta.period_number(0) == meta.feature_start
    assert meta.column("c_000").kind == "numeric"
    assert len(meta.columns) == len(meta_json["columns"])


def test_load_from_dir(tmp_path, meta_json: dict) -> None:
    (tmp_path / "meta.json").write_text(json.dumps(meta_json, ensure_ascii=False), encoding="utf-8")
    assert PanelMeta.load(tmp_path).dataset == "synth"


def test_missing_dir_says_which_section(tmp_path) -> None:
    with pytest.raises(MetaError, match="01 §4"):
        PanelMeta.load(tmp_path / "nope")


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda m: m.pop("contract_version"), "contract_version"),
        (lambda m: m.update(period_unit="fortnight"), "period_unit"),
        (lambda m: m.update(n_periods="12"), "n_periods"),
        (lambda m: m["columns"].append(dict(m["columns"][0])), "重复列名"),
        (lambda m: m["columns"][0].update(kind="vector"), "kind"),
        (lambda m: m["columns"][0].update(transform="zscore"), "transform"),
    ],
)
def test_structural_errors_name_the_field(meta_json: dict, mutate, match: str) -> None:
    mutate(meta_json)
    with pytest.raises(MetaError, match=match):
        PanelMeta.from_json(meta_json)


def test_enum_column_needs_n_values(meta_json: dict) -> None:
    for col in meta_json["columns"]:
        if col["kind"] == "enum":
            col.pop("n_values")
    with pytest.raises(MetaError, match="n_values"):
        PanelMeta.from_json(meta_json)


def test_hist_label_needs_window_and_lag(meta_json: dict) -> None:
    for col in meta_json["columns"]:
        if col["kind"] == "hist_label":
            col.pop("reveal_lag")
    with pytest.raises(MetaError, match="reveal_lag"):
        PanelMeta.from_json(meta_json)


def test_backfilled_key_presence_is_tracked(meta_json: dict) -> None:
    """空列表合法、整个键缺失不合法（01 §10），所以这两种情况必须分得开。"""
    assert PanelMeta.from_json(meta_json).has_backfilled_key is True
    meta_json["backfilled"] = []
    assert PanelMeta.from_json(meta_json).has_backfilled_key is True
    meta_json.pop("backfilled")
    assert PanelMeta.from_json(meta_json).has_backfilled_key is False


def test_split_source_defaults_to_provider(meta_json: dict) -> None:
    """01 §8 规则 1 说切分由数据方给；桥上做不到，所以如实登记 adapter（问题说明 3）。"""
    assert PanelMeta.from_json(meta_json).split_source == "adapter"
    meta_json.pop("split_source")
    assert PanelMeta.from_json(meta_json).split_source == "provider"
