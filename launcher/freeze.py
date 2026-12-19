"""00§5.1、01§8：受保护准备端按范围冻结七窗开发面板或仅五窗训练投影，不解码独立标签库。"""

import os
from pathlib import Path
import hashlib
import tempfile

from evaluator.development_vault import _projection
from launcher import core, round_jobs
from panel_io import taste
from panel_io.tables import ParquetSource
from panel_io.views import manifest, verify_view, view_digest
from rsi import guard, study, windows
from rsi.schema import digest, fields, file_hash, plain, read, require, save


def _copy(src, dst, expected=None):
    """不复用源文件 inode。拒绝特殊文件和复制期间发生的输入变化。"""
    plain(src)
    require(src.is_file() and src.stat().st_nlink == 1, "01§4：冻结输入须为独立普通文件")
    dst.parent.mkdir(parents=True, exist_ok=True)
    before = expected or file_hash(src)
    copied = hashlib.sha256()
    with src.open("rb") as source, dst.open("xb") as target:
        while chunk := source.read(1024*1024):
            copied.update(chunk)
            target.write(chunk)
        target.flush()
        os.fsync(target.fileno())
    # 有目录清单时由整树复查源文件，单独的证据文件仍在这里读回。
    require(file_hash(dst) == copied.hexdigest() == before
            and (expected is not None or file_hash(src) == before), "01§10：冻结期间文件变动")


def sources(value):
    """03§1：只接受显式指定的旧目录或准备端三路交付，不扫描相邻目录。"""
    if isinstance(value, dict):
        fields(value, "export truth vault")
        require(all(isinstance(v, str) and Path(v).is_absolute() for v in value.values()),
                "03§1：三路交付路径须为绝对路径")
        paths = {k: plain(Path(v)) for k, v in value.items()}
        guard.disjoint(*paths.values())
        return paths
    return {"legacy": plain(Path(value))}


def _build(source, root, names, *, training_only=False):
    schedule = [(role, end, aliases) for role, group in taste.DEVELOPMENT.items() for end, aliases in group.items()]
    if training_only:
        require("export" in source, "01§8：训练内研究仅接受显式投影")
        schedule = [item for item in schedule if item[0] == "train"]
    # 校验全部名字在任何面板访问之前。禁止从父目录发现测试、备用或锁定锚点。
    require(isinstance(names, list) and len(names) == len(schedule)
            and all(name in (*aliases, f"W{end}") for name, (_, end, aliases) in zip(names, schedule)),
            "01§2.1、02§5：须为批准的有序开发窗")
    split = "export" in source
    export = source["export" if split else "legacy"]
    vault_root = source["vault"] if split else export / "vault"
    _copy(export / ("coverage.json" if split else "evidence.json"), root / "evidence.json")
    if split and not training_only:
        require({p.name for p in (export / "views").iterdir()} == set(names)
                and all({p.name for p in source[k].iterdir()} == set(names[-2:]) for k in ("truth", "vault")),
                "01§4：交付窗口与批准范围不一致")
    evidence = read(root / "evidence.json")
    windows.verify(evidence)
    rows, truth = [], {}
    for name, (role, end, _) in zip(names, schedule, strict=True):
        if split:
            projected = plain(export / "views" / name)
            require(verify_view(projected, "yambda_5b/" + name, role), "01§10：缺少视图回执")
            panel = projected if role == "train" else plain(source["truth"] / name)
        else:
            panel = plain(export / "panel" / name)
        files = core.tree_digests(panel)
        features = [p for p in files if Path(p).parent == Path("features") and p.endswith(".parquet")]
        roster = "eval_users/" + round_jobs.TASK + ".parquet"
        training = role == "train"
        expected = {"meta.json", "labels.parquet", *features}
        if not training:
            expected.add(roster)
        elif "receipt.json" in files:
            expected.add("receipt.json")
        require(features and set(files) == expected, "01§4、§8：面板缺分片或包含越界文件")
        view = root / "views" / name
        full = root / "truth" / name
        for rel in expected - {"receipt.json"}:
            _copy(panel / rel, (view if training else full) / rel, files[rel])
        if not training:
            vault = plain(vault_root / name)
            vault_files = core.tree_digests(vault)
            require(set(vault_files) == {"test_labels.parquet"}, "01§4：标签库文件集不符")
            _copy(vault / "test_labels.parquet", root / "vault" / name / "test_labels.parquet", vault_files["test_labels.parquet"])
            for rel in [*features, roster]:
                _copy(full / rel, view / rel, files[rel])
            # _copy 已逐文件读回，inspect 还会独立核对落盘的完整快照。
            truth[name] = digest(dict(panel=files, vault=vault_files))
            require(vault_files == core.tree_digests(vault), "01§10：冻结期间标签库变化")
        require(files == core.tree_digests(panel), "01§10：冻结期间面板变化")
        raw = read((view if training else full) / "meta.json")
        save(view / "meta.json", _projection(raw), replace=True)
        save(view / "receipt.json", dict(validated="yambda_5b/"+name, role=role, files=manifest(view)))
        receipt = view_digest(view)
        if split:
            require(receipt == view_digest(projected), "01§10：交付投影与冻结内容不一致")
        rows.append(dict(anchor=name, role=role, feature_end=end, view_sha256=receipt,
                         eval_users_sha256=None if training else ParquetSource(view).eval_users_sha256(round_jobs.TASK)))
    catalog = dict(evidence_sha256=digest(evidence), views=rows)
    if split:
        origin = read(plain(export / "catalog.json"))
        if training_only:
            # 01§8：允许复用原开发交付的公开清单。只按五个事先校验的名字打开投影。
            fields(origin, "evidence_sha256 views")
            require(isinstance(origin["views"], list) and len(origin["views"]) in (5, 7),
                    "01§10：训练侧来源清单长度不符")
            origin = dict(origin, views=origin["views"][:5])
        require(digest(origin) == digest(catalog), "01§10：交付清单与重建结果不符")
    save(root / "catalog.json", catalog)
    save(root / "snapshots.json", truth)


def inspect(root, settings, *, training_only=False):
    """按正式执行端相同的检查重建范围。投递前重新核对，不能只看旧摘要。"""
    paths = {k: root / k for k in ("views", "truth", "vault")}
    catalog = read(root / "catalog.json")
    truth = read(root / "snapshots.json")
    options = dict(**settings, views=paths["views"], evidence=read(root / "evidence.json"), catalog=catalog)
    if training_only:
        from launcher import pwm_training
        require(truth == {} and not any(os.path.lexists(root / k) for k in ("truth", "vault")),
                "01§8：训练内快照禁止附带真值")
        graph = pwm_training.build(**options)
    else:
        graph = study.build(**options)
        round_jobs.preflight_inputs(paths, catalog["views"], truth)
    return dict(study_sha256=graph["study_sha256"], truth_sha256=truth)


def freeze(source, root, names, settings, *, training_only=False):
    """原子发布只读候选。新版本使用新目录，旧版本只能复验。"""
    source, root = sources(source), plain(root)
    guard.disjoint(*source.values(), root)
    if training_only:
        require("export" in source, "01§8：禁止从原始面板准备训练内快照")
    origin = str(source["legacy"]) if "legacy" in source else {k: str(v) for k, v in source.items()}
    with core.locked_directory(root.parent) as fd:
        if root.exists():
            require(all(not p.stat().st_mode & 0o222 and not p.is_symlink()
                        for p in [root, *root.rglob("*")]), "01§10：已冻结目录出现写权限或链接")
            require(read(root / "origin.json") == dict(source=origin, anchors=names),
                    "01§10：不能在同一位置切换来源或窗口")
            return inspect(root, settings, training_only=training_only)
        with tempfile.TemporaryDirectory(dir=root.parent) as temp:
            staging = Path(temp) / "candidate"
            _build(source, staging, names, training_only=training_only)
            save(staging / "origin.json", dict(source=origin, anchors=names))
            result = inspect(staging, settings, training_only=training_only)
            for path in staging.rglob("*"):
                path.chmod(0o550 if path.is_dir() else 0o440)
            # 跨目录 rename 需要对被移动目录有写权限。发布前仅准备账号可访问。
            staging.chmod(0o700)
            staging.rename(root)
            root.chmod(0o550)
            os.fsync(fd)
            return result
