"""M9§5.3：按快照导入既有开发回执，仅生成可溯源先验，不向试验或正式登记目录追加。

只消费明列的汇总和评测器输出。未记录的历史授权、独立性、试验次数和签名都不得补写。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path, PurePosixPath
import subprocess

from rsi import guard, schema
from rsi.artifact_check import premise
from rsi.policy import SEEDS
from rsi.recorded import bounded, check_evaluation, valid_hash


GROUPS = ("all", "outside")


def _load(path: Path, expected: str):
    data = guard.plain(path).read_bytes()
    premise(hashlib.sha256(data).hexdigest() == valid_hash(expected), "历史文件字节变化")
    return schema.decode(data)


class Sources:
    """只按显式索引读普通 JSON，不递归猜测同名实验或寻找可用候选。"""

    def __init__(self, root: Path, files: dict):
        self.root = guard.plain(root)
        premise(isinstance(files, dict) and files, "历史文件清单为空")
        for name, expected in files.items():
            path = PurePosixPath(name)
            premise(not path.is_absolute() and ".." not in path.parts and str(path) == name
                    and path.suffix == ".json" and "\\" not in name, "历史文件路径越界")
            valid_hash(expected)
        self.files = files
        self.used: set[str] = set()
        self.opened: set[tuple[int, int]] = set()

    def get(self, name: str):
        premise(name in self.files, "未登记的历史输入")
        premise(name not in self.used, "同一历史输入不得重复计作不同回执")
        path = guard.plain(self.root / name)
        stat = path.stat()
        identity = stat.st_dev, stat.st_ino
        premise(path.is_file() and identity not in self.opened, "历史文件非常规文件或存在硬链接别名")
        payload = _load(path, self.files[name])
        self.opened.add(identity)
        self.used.add(name)
        return payload

    def complete(self):
        premise(self.used == set(self.files), "历史清单存在未使用的输入")


def _receipts(sources, tag, group, references, cohort, spec):
    premise(references["tree"] == cohort["tree"] and references["receipts"] == cohort["receipts"]
            and len(cohort["receipts"]) == len(SEEDS), "历史树对照或评测回执绑定错误")
    people, reports = set(), {}
    for seed, mapping in zip(SEEDS, cohort["receipts"], strict=True):
        premise(len(mapping) == 2, "缺一档重采样核对")
        for path, expected in mapping.items():
            name = f"{tag}/{path}"
            premise(sources.files.get(name) == expected, "批次与清单记录的来源不同")
            payload = sources.get(name)
            people.add(check_evaluation(payload, seed, spec["panel"], spec["task"]))
            premise(payload["name"] == group and payload["pairs"], "人群或历史配对缺失")
            draws = {p["n_boot"] for p in payload["pairs"].values()}
            premise(len(draws) == 1 and all(p["seed_a"] == p["seed_b"] == seed and p["n"] == payload["n"]
                                          for p in payload["pairs"].values()), "重采样、应评人数或种子混用")
            key = seed, draws.pop()
            premise(key not in reports, "重复的历史回执")
            reports[key] = payload
    premise(set(reports) == {(s, n) for s in SEEDS for n in (1000, 10000)} and len(people) == 1,
            "同一比较须齐备三种子和两份回执，且人群固定")
    return reports, people.pop()


def _evidence(row, group, cohort, ref, reports):
    arm, base = row["arm"], row["base"]
    data = row[group]
    # 兼容旧回执反向记录对照和候选的顺序。只校验符号与区间端点，不重做指标或判定。
    key = f"{arm}_vs_{base}"
    reverse = key not in cohort["pairs"]
    if reverse:
        key = f"{base}_vs_{arm}"
    pair = cohort["pairs"][key]
    sign = -1 if reverse else 1
    draws = pair["n_boot"]
    premise(data["bootstrap"] == draws and [r["seed"] for r in data["rows"]] == SEEDS
            and [r["seed"] for r in pair["intervals"]] == SEEDS,
            "历史对照重采样数或种子不符")
    for item, interval, seed in zip(data["rows"], pair["intervals"], SEEDS, strict=True):
        raw = reports[seed, draws]["pairs"][key]
        for metric in ("auc", "ap"):
            low, high = raw["ci_" + metric]
            premise(interval["ci_" + metric] == [low, high] and interval[metric] == raw["d_" + metric],
                    "批次回执与对应种子结果不同")
            expected = [-high, -low] if reverse else [low, high]
            premise(bounded(low, signed=True) <= bounded(high, signed=True)
                    and bounded(item[metric], signed=True) == sign * raw["d_" + metric]
                    and item["ci_" + metric] == expected, "历史逐种子结果与原始回执不同")
            for model in (arm, base):
                premise(reports[seed, 1000]["metrics"][model][metric] == reports[seed, 10000]["metrics"][model][metric],
                        "历史重采样前后模型指标变动")
    tree = ref["networks"][arm]
    mean = cohort["means"][arm]
    premise(data["absolute"] == mean["auc"] == tree["auc"] and data["average_precision"] == mean["ap"]
            and data["fixed"] == tree["fixed"] and data["matched"] == tree["matched"]
            and all(data[m] == sign * pair[m] for m in ("auc", "ap")), "历史汇总数值与已登记对照不同")
    return {"mean_d_auc": bounded(data["auc"], signed=True), "mean_d_ap": bounded(data["ap"], signed=True),
            "auc": bounded(data["absolute"]), "ap": bounded(data["average_precision"]),
            "fixed_tree_delta": bounded(data["fixed"], signed=True),
            "matched_tree_delta": bounded(data["matched"], signed=True),
            "n_boot": draws, "paired_receipt_sha256": schema.digest(data["rows"])}


def history(sources: Sources, spec: dict):
    schema.fields(spec, "panel task review references batches expected_configs")
    schema.identifier(spec["task"])
    schema.number(spec["expected_configs"], integer=True, minimum=1)
    index = spec["batches"]
    premise(isinstance(index, dict) and index, "未声明历史批次")
    selected = defaultdict(list)
    for row in sources.get(spec["review"]):
        if row["tag"] in index:
            selected[row["tag"]].append(row)
    fixed = sources.get(spec["references"])
    premise(set(selected) == set(index), "历史批次不全")
    people = {}
    priors = []
    for tag in sorted(selected):
        schema.identifier(tag)
        entry = index[tag]
        summary = sources.get(entry)
        items = selected[tag]
        arms = {schema.identifier(i["arm"]) for i in items}
        controls = {schema.identifier(i["base"]) for i in items}
        premise(len(items) == len(arms) and len(controls) == 1 and arms.isdisjoint(controls),
                "同批候选重复或对照混用")
        panels = {}
        for group in GROUPS:
            ref = fixed[tag][group]
            premise(arms | controls == set(ref["networks"]), "历史对照不完整，不能只导入表现好的候选")
            reports, population = _receipts(sources, tag, group, ref, summary["cohorts"][group], spec)
            premise(people.setdefault(group, population) == population, "历史批次更换应评人群")
            panels[group] = reports
        for row in sorted(items, key=lambda item: item["arm"]):
            premise(row["source"] == sources.files[entry] and type(row["direction"]) is bool
                    and type(row["threshold"]) is bool, "历史摘要或筛选标志缺失")
            scores = {g: _evidence(row, g, summary["cohorts"][g], fixed[tag][g], panels[g]) for g in GROUPS}
            priors.append({"batch": tag, "candidate": row["arm"], "reference": row["base"],
                           "source_sha256": row["source"], "scores": scores,
                           "legacy_direction_flag": row["direction"], "legacy_screen_flag": row["threshold"]})
    premise(len(priors) == spec["expected_configs"] and people["all"][0] != people["outside"][0]
            and people["all"][1] > people["outside"][1], "配置数量或两组人群不符")
    return {"panel": spec["panel"], "task": spec["task"], "batches": len(index),
            "receipts": len(index) * len(GROUPS) * len(SEEDS) * 2, "candidates": len(priors),
            "legacy_direction_flags": sum(p["legacy_direction_flag"] for p in priors),
            "legacy_screen_flags": sum(p["legacy_screen_flag"] for p in priors), "priors": priors}


def replay(root, manifest, expected):
    header = _load(manifest, expected)
    schema.fields(header, "schema_version snapshot_id sources history ranks")
    premise(header["schema_version"] == "rsi-history-v1", "未知历史输入版本")
    tag = schema.identifier(header["snapshot_id"])
    sources = Sources(root, header["sources"])
    data = {"scope": "historical_development", "snapshot_id": tag, "manifest_sha256": expected,
            "used_for_selection": True, "registrable": False, "promoted": False, "screening_enabled": False,
            "historical_trial_count": None, "new_trials": 0, "new_queries": 0, "history_review_required": True}
    premise(header["history"] or header["ranks"], "不能导入空快照")
    if header["history"] is not None:
        data["history"] = history(sources, header["history"])
    if header["ranks"] is not None:
        from rsi.extrapolation import paired_ranks

        data["extrapolation"] = paired_ranks(sources, header["ranks"])
    sources.complete()
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True, help="按导入前冻结的原字节核对")
    parser.add_argument("--code-root", type=Path, default=guard.SOURCE)
    parser.add_argument("--out", type=Path, required=True, help="只写独立先验文件，禁止覆盖不同内容")
    args = parser.parse_args(argv)
    try:
        code, root, manifest, out = map(guard.plain, (args.code_root, args.source_root, args.manifest, args.out))
        guard.disjoint(code, out)
        guard.disjoint(guard.SOURCE, out)
        guard.disjoint(root, out)
        guard.disjoint(manifest, out)
        schema.require(out.suffix == ".json" and out.name not in {"head.json", "comparison.json", "release.json"},
                       "03§5.1：先验只能使用独立的 JSON 文件", "POLICY_BLOCKED")
        status = guard.integrity(code, formal=False)
        premise(status["status"] == "development", "历史回放只在开发区执行")
        version, env = guard.installed(code)
        result = replay(root, manifest, args.manifest_sha256)
        controller = {p.name: schema.file_hash(p) for p in Path(__file__).resolve().parent.glob("*.py")}
        result["replayed_with"] = {"code_version": version, "environment": env, "source": guard.code_digest(code),
                                   "controller_sha256": schema.digest(controller)}
        schema.save(out, result)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, subprocess.SubprocessError):
        print("03§5.1：历史输入、环境或来源回执不一致，拒绝写入先验")
        return 2
    print(schema.canonical({"sha256": schema.file_hash(out), "scope": result["scope"],
                            "registrable": False, "screening_enabled": False}).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
