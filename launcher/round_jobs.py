"""03§1.1、02§6：从重新计算的首轮任务图构造挂载，只有评测器打开真值。"""

from pathlib import Path

from evaluator.access import check_access_logs
from evaluator.compare import compare
from evaluator.development_vault import check_snapshot, validated
from evaluator.premise import RunDir, parse_data_usage
from evaluator.verdict import Expect
from launcher import core
from launcher.sandbox import Sandbox
from panel_io import integrity, taste
from panel_io.meta import PanelMeta, meta_fingerprint
from panel_io.tables import ParquetSource
from panel_io.views import view_digest
from rsi import first_round
from rsi.schema import Blocked, digest, plain, read, require, save

TASK = "drop_50"


def preflight_inputs(paths, rows, truth):
    """01§5、§10：发放首次额度前复核七窗。对外不返回名单、标签内容或评测统计。"""
    require([(r["role"], r["feature_end"]) for r in rows]
            == [(role, end) for role, ends in taste.DEVELOPMENT.items() for end in ends],
            "01§2.1、02§5：须按顺序提供五个训练窗和两个判定窗", "PREMISE_FAILED")
    try:
        fingerprints = set()
        for row in rows:
            anchor, role = row["anchor"], row["role"]
            view = plain(paths["views"] / anchor)
            meta = PanelMeta.load(view, allow_view=True)
            taste.check_development(meta, role)
            fingerprints.add(meta_fingerprint(meta))
            require(meta.anchor == anchor and meta.feature_end == row["feature_end"],
                    "01§5：首轮视图与登记的锚点不符", "PREMISE_FAILED")
            if role == "train":
                # 宿主对训练标签只核对回执。独立端须把实际文件和挂载列也核对完。
                mounts = core.panel_mounts(view, role, task=TASK)
                require([m["reads"] for m in mounts] == ["features", "labels:" + TASK]
                        and all(m["view_sha256"] == row["view_sha256"] for m in mounts),
                        "01§8、03§1.1：训练投影的列或回执不符", "PREMISE_FAILED")
            else:
                check_snapshot(plain(paths["truth"] / anchor), plain(paths["vault"] / anchor), TASK,
                               truth[anchor], view, row["view_sha256"], row["eval_users_sha256"])
        require(len(fingerprints) == 1, "01§9：首轮七窗的结构或冻结坐标不一致", "PREMISE_FAILED")
    except Blocked:
        raise
    except (OSError, TypeError, ValueError, KeyError, core.LaunchError) as exc:
        raise Blocked(f"01§5、§8、§10：开发窗 {anchor} 的投影或冻结材料核对失败",
                      "PREMISE_FAILED") from exc


def request(ctx, job):
    paths = ctx.paths
    train = job["role"] == "train"
    directory = paths["state"]
    recipe = parent = None
    if train:
        rows = ctx.settings["catalog"]["views"][:-2]
        panels = [plain(paths["views"] / r["anchor"]) for r in rows]
        recipes = paths["code"] / "recipes"
        if job["backend"] == "cpu":
            grid = first_round._grid(recipes)
            params = next(r["recipe"] for r in grid if r["arm"] == job["arm"])
            recipe = directory / "recipes" / (job["arm"] + ".json")
            save(recipe, params)
        elif getattr(ctx, "pair", None):
            # 04§4：仅落盘独立端从已签反馈重建的配方，不能让宿主传入路径或覆盖上轮。
            params = ctx.pair[job["arm"]]
            recipe = directory / "recipes" / (job["recipe_sha256"] + ".json")
            save(recipe, params)
        else:
            recipe = recipes / (job["arm"] + ".json")
        require(digest(read(recipe)) == job["recipe_sha256"], "03§5：配方漂移")
    else:
        parent = directory / "outputs" / job["model"]
        panels = [plain(paths["views"] / job["panel"].split("/")[1])]
        require(ParquetSource(panels[0]).eval_users_sha256(TASK) == job["eval_users_sha256"],
                "01§8：推理前名单摘要不符")
    expected = job["view_sha256"] if train else [job["view_sha256"]]
    checked = getattr(ctx, "checked_views", {})
    for panel, required in zip(panels, expected, strict=True):
        if panel not in checked:
            checked[panel] = view_digest(panel)
        require(checked[panel] == required, "01§10：冻结视图漂移")
    return core.LaunchRequest(role=job["role"], task=TASK, panels=panels, formal=True,
                              out=directory / "outputs" / job["fingerprint"], key=ctx.key,
                              registry=directory / "registry", seed=job["seed"] if train else None,
                              recipe=recipe, model=parent, question_id=job["fingerprint"],
                              extra_args=["--quiet"] + (["--require-npu"] if job["backend"] == "npu" else []))


def execute(ctx, job, seconds):
    req = request(ctx, job)
    sandbox = Sandbox(ctx.record["site"], int(job["backend"] == "npu"), seconds, ctx.record["expires"])
    return core._launch(req, sandbox=sandbox)


def inspect(ctx, job):
    req = request(ctx, job)
    log = core.verify_access_log(req.out, core.read_key(ctx.key), req.registry)
    report = read(req.out / (job["role"] + "_report.json"))
    require(log["exit_code"] == 0 and log["question_id"] == job["fingerprint"]
            and log["env_id"] == ctx.record["env_id"] and log["integrity"] == "verified"
            and log["role"] == job["role"] and log["task"] == report["task"] == TASK
            and report["device"].split(":")[0] == job["backend"]
            and log["devices"] == int(job["backend"] == "npu"), "03§1.1：签名记录与任务不符")
    if job["role"] == "train":
        require(log["self_report"] == dict(checked=True, undeclared=[], not_mounted=[])
                and log["seed"] == report["seed"] == job["seed"]
                and log["recipe_sha256"] == integrity.sha256_file(req.recipe)
                and report["recipe_sha256"] == job["recipe_sha256"]
                and not report["early_stopping"]["enabled"] and not report["ledger"]["unsafe_read"]
                and [r["view_sha256"] for r in report["anchors"]] == job["view_sha256"],
                "03§1.1：训练自报与实际挂载不符")
        if log["devices"]:
            require(0 < report["memory"]["peak_bytes"] * 10 <= ctx.record["memory_bytes"] * 9,
                    "03§4：显存越界", "RESOURCE_LIMIT_EXCEEDED")
    else:
        require(report["panel"] == job["panel"] and report["view_sha256"] == job["view_sha256"]
                and report["eval_users"]["sha256"] == job["eval_users_sha256"]
                and Path(report["model"]) == req.model and report["users_per_second"] > 0,
                "02§6：预测来源不符")
    return log, report


def population(report):
    rows = [{k: a[k] for k in ("panel", "cutoff", "n_train", "sha256")} for a in report["anchors"]]
    return digest(dict(rows=rows, train=report["training_population"], validation=report["val_split"]))


def evaluate(ctx, question, jobs, records):
    checked = integrity.require("evaluator", formal=True)
    anchor = question["panel"].split("/")[1]
    panel = plain(ctx.paths["truth"] / anchor)
    vault = plain(ctx.paths["vault"] / anchor)
    row = next(r for r in ctx.settings["catalog"]["views"][-2:] if r["anchor"] == anchor)
    meta, source = validated(panel, vault, TASK, ctx.record["truth_sha256"][anchor],
                             plain(ctx.paths["views"] / anchor), row["view_sha256"], question["eval_users_sha256"])
    require(meta.panel_id == question["panel"] and meta.tasks[TASK].eval_users.sha256 == question["eval_users_sha256"],
            "02§6：应评名单不符")
    protocol = question["protocol"]
    runs, access = [], []
    for side in ("candidate", "reference"):
        keys = question["predictions"][side]
        reports = tuple(records[jobs[k]["model"]][1] for k in keys)
        usage = tuple(u for report in reports for u in parse_data_usage(report["data_usage"]))
        run = RunDir(name=side, seeds=tuple(jobs[k]["seed"] for k in keys), usage=usage, reports=reports,
                     prediction_paths=tuple(ctx.paths["state"] / "outputs" / k for k in keys))
        runs.append(run)
        access.append(check_access_logs(run, meta, side=side, view=protocol["view"], key_path=ctx.key,
                                        registry=ctx.paths["state"] / "registry", strict=True, task=TASK,
                                        require_verified_integrity=True, expected_env_id=ctx.record["env_id"]))
    value = compare(meta, source, *runs, task=TASK, view=protocol["view"], access=access,
                    expect=Expect(protocol["expect"], delta=protocol["delta"]), n_boot=protocol["n_boot"],
                    seed=protocol["bootstrap_seed"], integrity_status=checked.status)
    require(value.registrable and value.coverage.ok and len(value.pairs) == 3, "02§6：不可登记或种子不齐")
    return value.to_json()
