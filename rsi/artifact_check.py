"""03§5.1：检查每个臂、种子与视图的绑定关系。签名验证和判定一律交由受保护命令。"""

from __future__ import annotations

import math
from pathlib import Path
import re

from rsi.schema import TARGET_CONTRACT_SET, digest, file_hash, number, plain, read, require


def premise(ok, text):
    require(ok, "02§6、03§1.1：" + text, "PREMISE_FAILED")


def check_usage(report: dict) -> None:
    """不能因为截止期正确就忽略 split 或者绕过读取记录的行为。"""
    premise("unsafe_read" not in report and report.get("ledger", {}).get("unsafe_read") == [],
            "出现未授权读取记录")

    def walk(entries):
        premise(isinstance(entries, list) and entries, "缺读取用途")
        for entry in entries:
            premise(isinstance(entry, dict) and entry.get("split") in (None, "train")
                    and entry.get("use") in ("norm_stats", "finetune", "pretrain", "inherited"),
                    "读取切分或用途越界")
            if entry["use"] == "inherited":
                walk(entry.get("data_usage"))
            else:
                premise("data_usage" not in entry and type(entry.get("cutoff")) is int, "读取截止期缺失")
                reads = entry.get("reads")
                premise(isinstance(reads, str) and (reads == "features" or reads.startswith("labels:")),
                        "未登记的读取对象")
                if reads.startswith("labels:"):
                    premise(entry.get("split") == "train" and entry["use"] == "finetune", "监督用途不符")
                else:
                    premise("split" not in entry and entry["use"] in ("norm_stats", "pretrain"), "特征用途不符")

    walk(report.get("data_usage"))


def check_schedule(report, train, task, seed, *, normalization=True):
    """01§8、§9：按冻结的逐窗计划核对直接训练，不能只看最大的标签截止期。"""
    panels = [v["panel"] for v in train]
    premise(panels and len(set(panels)) == len(panels) and report.get("panels") == panels
            and report.get("pretrain_panels", []) == [] and not report.get("init")
            and not report.get("unsafe_read") and not report.get("ledger", {}).get("unsafe_read")
            and report.get("task") == task and type(report.get("seed")) is int and report["seed"] == seed,
            "01 §9：种子、任务或登记面板不符")
    expected = []
    for view in train:
        if normalization:
            expected.append((view["panel"], "features", "norm_stats", view["feature_end"], None))
        for name, end in [(task, view["available_at"]), *view.get("auxiliary", {}).items()]:
            expected.append((view["panel"], "labels:" + name, "finetune", end, "train"))
    uses = report.get("data_usage")
    premise(isinstance(uses, list) and len(uses) == len(expected) and all(
        isinstance(u, dict) and type(u.get("cutoff")) is int and "data_usage" not in u for u in uses),
        "01 §8、§9：逐窗读取记录缺失或重复")
    actual = [(u.get("panel"), u.get("reads"), u.get("use"), u.get("cutoff"), u.get("split")) for u in uses]
    premise(len(set(expected)) == len(expected) and all(actual.count(row) == 1 for row in expected),
            "01 §8、§9：逐窗用途、切分或截止期不符")


def same_training_population(left, right, *, fingerprint, views):
    """02§7：同输入对照须逐窗对齐人群与视图。特征摘要由独立冻结的视图提供。"""
    def valid(value):
        return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None

    for r in (left, right):
        premise(r.get("model", {}).get("meta_fingerprint") == fingerprint and valid(fingerprint),
                "01 §3、§9：特征定义或拟合摘要不符")
    premise(left.get("adapter_fitted", []) == right.get("adapter_fitted", []),
            "01 §9：上游拟合产物不同")
    a, b = left["anchors"], right["anchors"]
    premise(a and len(a) == len(b) == len(views), "01 §8：登记窗口数不同")
    for x, y, view in zip(a, b, views, strict=True):
        premise(x["panel"] == view["panel"] and x["cutoff"] == view["available_at"]
                and type(x["n_train"]) is int and x["n_train"] > 0 and valid(x.get("sha256"))
                and all(x[key] == y.get(key) for key in ("panel", "cutoff", "n_train", "sha256")),
                "01 §8：同窗人群、监督或样本数不同")
        premise(x.get("view_sha256") == y.get("view_sha256") == view["view_sha256"]
                and valid(view.get("view_sha256")), "01 §8：训练视图不同")
    premise(left["train_users"] == right["train_users"]
            and left["metrics"]["n_train"] == right["metrics"]["n_train"] == sum(x["n_train"] for x in a)
            and left["metrics"]["n_val"] == right["metrics"]["n_val"],
            "01 §8：训练或验证人数不同")


def check_forecast(report, train, task, view):
    """02§2、§6：推理绑定同一训练来源、同一清单和同一推理视图。"""
    premise(report.get("view_sha256") == view["view_sha256"], "01 §8：推理视图不同")
    premise(report["task"] == task and report["panel"] == view["panel"]
            and report["model_dataset"] == train[-1]["panel"]
            and report["model_latest_cutoff"] == max(t["available_at"] for t in train) <= view["feature_end"]
            and report["eval_users"]["sha256"] == view["eval_users"] and report["n_users"] > 0,
            "模型来源、推理清单或模型截止期不符")


def charge(record, policy, stage):
    """03§4.2：同时核对单卡墙钟与启动器卡时。CPU 启动器的逻辑设备数不折算为 NPU 卡时。"""
    seconds = number(record["wall_seconds"])
    cost = number(record["card_hours"])
    role = "train" if stage == "train" else "predict"
    premise(record["role"] == role and type(record["exit_code"]) is int
            and record["signature"] and record["task"] == policy["task"], "计费记录角色、签名或任务不符")
    if policy["backend"] == "npu":
        # 启动器以毫秒记录时长、以六位小数记录卡时，舍入最大误差合计约 6.39e-7 卡时。
        premise(type(record["devices"]) is int and record["devices"] == 1
                and abs(seconds / 3600 - cost) <= 6.4e-7, "单卡用量与启动器墙钟不符")
    else:
        premise(policy["backend"] == "cpu", "未登记的计费设备")
        cost = 0.0
    return dict(stage=stage, run_id=record["run_id"], record_sha256=digest(record),
                exit_code=record["exit_code"], card_hours=cost)


def _record(folder: Path, role: str, task: str, question: str, required: set[str]) -> dict:
    plain(folder)
    files = list(folder.iterdir())
    premise(all(p.is_file() and not p.is_symlink() and p.stat().st_size > 0 for p in files)
            and {f.name for f in files} == required | {"access_log.json"}, "签名目录有多余、缺失或空文件")
    record = read(folder / "access_log.json")
    premise(record["artifacts"] == {f: file_hash(folder / f) for f in required}, "签名产物内容不符")
    premise(record["role"] == role and record["task"] == task and record["question_id"] == question
            and record["exit_code"] == 0 and record["signature"], "问题、角色、任务、退出状态或签名缺失")
    return record


def _mounts(views, task, role):
    result = []
    for view in views:
        panel = view["panel"]
        base = dict(panel=panel, dataset=panel.split("/")[0], view_sha256=view["view_sha256"])
        result.append(dict(base, reads="features", cutoff=view["feature_end"]))
        if role == "train":
            result.append(dict(base, reads=f"labels:{task}", cutoff=view["available_at"], split="train"))
            # 01§8：JSON 对象规范化会重排键名。挂载次序按原始配方的任务头列表核对。
            aux = view.get("auxiliary", {})
            order = view.get("task_order", [task])
            premise(isinstance(order, list) and order and order[0] == task and len(order) == len(aux) + 1
                    and task not in aux and set(order[1:]) == set(aux), "辅助监督次序或任务不一致")
            for name in order[1:]:
                premise(type(aux[name]) is int and view["feature_end"] < aux[name] <= view["available_at"],
                        "辅助监督越过授权截止期")
                result.append(dict(base, reads=f"labels:{name}", cutoff=aux[name], split="train"))
        else:
            premise(not view.get("auxiliary") and view.get("task_order", [task]) == [task],
                    "推理视图不得带辅助监督")
            result.append(dict(base, reads=f"eval_users:{task}", cutoff=view["feature_end"]))
    return result


def _projected_heads(train, report, recipe):
    if not any("task_order" in v for v in train):
        return
    # 01§8：头的次序也决定区间损失的含义。仅比较标签名集合会漏掉头位置错误。
    tasks = recipe["model"].get("tasks")
    anchors = report.get("anchors", [])
    premise(isinstance(tasks, list) and tasks and tasks[0] == report["task"]
            and len(train) == len(anchors) and all(
                v.get("task_order") == tasks and a.get("auxiliary") == tasks[1:]
                and a["cutoff"] == v["available_at"] for v, a in zip(train, anchors, strict=True)),
            "训练报告、模型头与逐窗监督投影不一致")


def training(folder: Path, policy: dict, plan: dict, recipe: dict, seed: int) -> tuple[dict, dict]:
    task = policy["task"]
    record = _record(folder, "train", task, plan["question_id"],
                     {"train_report.json", "model.safetensors", "config.json"})
    report = read(folder / "train_report.json")
    config = read(folder / "config.json")
    check_usage(report)
    check_schedule(report, plan["train"], task, seed)
    _projected_heads(plan["train"], report, recipe)
    panels = {v["panel"]: v["contract_version"] for v in plan["train"]}
    premise(config["contract_target"] == report["contract_target"] == TARGET_CONTRACT_SET
            and config["panel_contract_versions"] == report["panel_contract_versions"] == panels
            and [(a["panel"], a["view_sha256"]) for a in report["anchors"]]
            == [(v["panel"], v["view_sha256"]) for v in plan["train"]], "面板版本或训练视图摘要不同")
    premise(record["mounts"] == _mounts(plan["train"], task, "train")
            and not record["parents"] and not record["inherited"], "训练来源或可见监督与计划不符")
    premise(record["self_report"] == {"checked": True, "undeclared": [], "not_mounted": []},
            "训练挂载与自报不同")
    premise(record["seed"] == report["seed"] == seed and report["task"] == config["task"] == task
            and report["panels"] == policy["train_panels"] and report["pretrain_panels"] == [],
            "训练报告与计划不符")
    premise(record["devices"] == report["devices"] == 1 and report["device"].split(":")[0] == policy["backend"],
            "实际训练设备与计划不同")
    premise(report["recipe_sha256"] == report["recipe"]["sha256"] == digest(recipe)
            and report["early_stopping"]["enabled"] is False
            and len(report["epochs"]) == recipe["train"]["epochs"], "配方摘要或训练轮数不符")
    for group in ("model", "train"):
        for name, value in recipe[group].items():
            premise(report["recipe"][group].get(name) == value, f"实际配置不符 {group}.{name}")
    premise(config["model"] == report["recipe"]["model"] and config["meta_fingerprint"]
            == report["model"]["meta_fingerprint"] and report["order_fingerprint"]["train"],
            "模型定义或读取顺序不符")
    limit = policy["limits"]
    peak = report["memory"]["peak_bytes"]
    if policy["backend"] == "cpu":
        premise(peak is None, "CPU 不得冒充显存验收")
    else:
        require(number(peak, integer=True, minimum=1) * 10 <= limit["memory_bytes"] * 9,
                "03§4.1：单卡峰值超过容量的 90%", "RESOURCE_LIMIT_EXCEEDED")
    require(number(record["wall_seconds"]) <= limit["timeout_seconds"], "03§4.1：训练时长超限",
            "RESOURCE_LIMIT_EXCEEDED")
    return record, report


def prediction(folder: Path, policy: dict, plan: dict, model_dir: Path, parent: dict, view: dict) -> dict:
    task = policy["task"]
    record = _record(folder, "predict", task, plan["question_id"], {"predict_report.json", "result_0.csv"})
    report = read(folder / "predict_report.json")
    check_forecast(report, plan["train"], task, view)
    premise(report["panel_contract_version"] == view["contract_version"], "推理面板版本不符")
    premise(record["mounts"] == _mounts([view], task, "inference"), "推理挂载不符或出现监督标签")
    premise(len(record["parents"]) == 1 and record["parents"][0]["run_id"] == parent["run_id"]
            and record["parents"][0]["record_sha256"] == digest(parent)
            and record["parents"][0]["artifacts"] == parent["artifacts"], "预测与发布权重的继承链不符")
    for k in ("env_id", "integrity", "code_sha256"):
        premise(record[k] == parent[k], "训练和推理版本不同")
    premise(Path(report["model"]) == model_dir and report["device"].split(":")[0] == policy["backend"],
            "模型或设备不符")
    number(report["users_per_second"])
    return record


def comparison(payload: dict, policy: dict, plan: dict, view: dict, runs: dict) -> dict:
    """只投影授权的聚合字段。开发环境即使签名完整也不得进入正式登记。"""
    premise(payload["integrity"]["status"] == "development" and payload["mode"] == "judged"
            and payload["view"] == "oot" and payload["panel"] == view["panel"]
            and payload["task"] == policy["task"] and payload["coverage"]["ok"]
            and not payload["premise_failures"], "覆盖、口径或截止期前提未过")
    premise(payload["registrable"] is False and len(payload["access"]) == 2
            and {r["side"] for r in payload["access"]} == {"candidate", "reference"},
            "开发态产物不得标为可登记或两侧读取记录不全")
    for access in payload["access"]:
        side = access["side"]
        expected = runs[side]
        premise(access["status"] == "verified" and not access["failures"]
                and len(access["runs"]) == len(policy["seeds"]) == payload["n_seeds"][side],
                "缺种子或签名未验证")
        for actual, run_id in zip(access["runs"], expected, strict=True):
            premise(actual["run_id"] == run_id and actual["question_id"] == plan["question_id"]
                    and actual["role"] == "predict" and actual["status"] == "verified"
                    and actual["integrity"] == "development", "推理回执与种子映射不符")
    result = payload["judgement"]
    premise(result["direction"] in ("更高", "更低", "持平", "证据不足")
            and result["verdict"] in ("通过", "未通过", "证据不足"),
            "02§6：判定包含未授权字段值")
    for key in ("mean_d_auc", "mean_d_ap", "sigma0", "threshold"):
        premise(type(result[key]) in (float, int) and math.isfinite(result[key])
                and (key.startswith("mean_d_") or result[key] >= 0), "02§6：判定标量缺失或越界")
    premise(result["n_pairs"] == len(policy["seeds"]) and result["expect"] == plan["question"]["expect"]
            and result["delta"] == policy["delta"], "配对数、期望或退化幅度被改动")
    return {k: result[k] for k in ("direction", "verdict", "mean_d_auc", "mean_d_ap", "sigma0", "threshold")}


def classify(stderr: str, *, timeout=False, premise_failed=False) -> str:
    if timeout:
        return "TIMEOUT"
    s = stderr.lower()
    if any(x in s for x in ("nonfinite", "非有限", "loss=nan", "loss=inf", "分数越界")):
        return "DIVERGED"
    if any(x in s for x in ("out of memory", "outofmemory", "memoryerror", "cannot allocate memory", "oom")):
        return "OOM"
    if premise_failed or any(x in s for x in ("01§", "01 §", "02§6", "00§5", "03§1.1", "签名", "unsafe_read")):
        return "PREMISE_FAILED"
    return "INFRA_ERROR"
