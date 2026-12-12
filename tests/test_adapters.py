"""适配器的测试：下载、落周表、出面板。

每条不变量都配一个反例：只测「正常情况跑得通」的话，守卫写坏了也看不出来。反例在
`test_*_反例` 里，断言该抛就抛。

端到端那几条用 `adapters.sample` 造的小样本（见那个模块的说明：沙箱连不上数据集的下载
源，真实样本一个字节都没拿到），所以它们证明的是「格式和算法对得上」，不是任何关于真实
数据分布的结论。
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adapters import anchors, download, panel, sample, split
from adapters.sources import YAMBDA, DatasetSource, RemoteFile
from adapters.weekly import (
    WeeklyColumn,
    WeeklyError,
    WeeklyStore,
    duplicate_weeks,
    merge_fingerprints,
    shares,
    week_fingerprints,
    write_store,
)

# ---------------------------------------------------------------- 假 Hub


class _Resp(io.BytesIO):
    """够用的假响应：支持 with、read(n)、status。"""

    def __init__(self, data: bytes, status: int = 200) -> None:
        super().__init__(data)
        self.status = status

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class FakeHub:
    """照 Hugging Face 三个地址的形状回数据，记下每次请求，可以指定在第几次断掉。"""

    def __init__(self, files: dict[str, bytes], *, sha: str = "a" * 40, honor_range: bool = True) -> None:
        self.files = files
        self.sha = sha
        self.honor_range = honor_range
        self.requests: list[tuple[str, str | None]] = []
        self.cut_after: int | None = None  # 第一次只给这么多字节就断
        self.corrupt: set[str] = set()

    def __call__(self, req, timeout):  # noqa: ARG002 - 跟 Opener 对齐
        url = req.full_url
        rng = req.headers.get("Range")
        self.requests.append((url, rng))
        if "/api/" in url and "/revision/" in url:
            return _Resp(json.dumps({"sha": self.sha}).encode())
        if "/api/" in url and "/tree/" in url:
            directory = url.split(f"/tree/{self.sha}", 1)[1].lstrip("/")
            entries = [
                {
                    "type": "file",
                    "path": p,
                    "size": len(b),
                    "lfs": {"oid": hashlib.sha256(b).hexdigest(), "size": len(b)},
                }
                for p, b in self.files.items()
                if (p.rsplit("/", 1)[0] if "/" in p else "") == directory
            ]
            return _Resp(json.dumps(entries).encode())
        for p, b in self.files.items():
            if url.endswith("/" + p):
                if p in self.corrupt:
                    b = b[:-1] + bytes([(b[-1] + 1) % 256])
                start = int(rng.split("=")[1].split("-")[0]) if rng else 0
                if start and not self.honor_range:
                    return _Resp(b, status=200)
                body = b[start:]
                if self.cut_after is not None:
                    body, self.cut_after = body[: self.cut_after], None
                return _Resp(body, status=206 if start else 200)
        raise urllib.error.HTTPError(url, 404, "not found", None, None)


def _source(files: dict[str, bytes]) -> DatasetSource:
    return DatasetSource(
        key="fake",
        repo_id="org/fake",
        license="Apache-2.0",
        files=tuple(RemoteFile(p, len(b)) for p, b in files.items()),
    )


def _client(hub: FakeHub) -> download.HubClient:
    return download.HubClient(endpoint="https://hub.invalid", retries=2, opener=hub)


@pytest.fixture
def hub_files() -> dict[str, bytes]:
    return {"flat/a.parquet": b"0123456789" * 1000, "meta/b.json": b'{"x":1}'}


# ---------------------------------------------------------------- 下载


def test_下载并校验(tmp_path: Path, hub_files: dict[str, bytes]) -> None:
    hub = FakeHub(hub_files)
    src = _source(hub_files)
    planned = download.plan(_client(hub), src, hub.sha, src.files)
    for pf in planned:
        download.fetch_one(_client(hub), src, hub.sha, pf, tmp_path / pf.path, log=lambda _m: None)
    for p, b in hub_files.items():
        assert (tmp_path / p).read_bytes() == b
    # 第二遍不该再发文件请求：已有且校验通过就跳过
    hub.requests.clear()
    for pf in planned:
        download.fetch_one(_client(hub), src, hub.sha, pf, tmp_path / pf.path, log=lambda _m: None)
    assert not [u for u, _ in hub.requests if "resolve" in u]


def test_断了续传(tmp_path: Path, hub_files: dict[str, bytes]) -> None:
    hub = FakeHub(hub_files)
    hub.cut_after = 500
    src = _source(hub_files)
    pf = download.plan(_client(hub), src, hub.sha, src.files)[0]
    download.fetch_one(_client(hub), src, hub.sha, pf, tmp_path / pf.path, log=lambda _m: None)
    assert (tmp_path / pf.path).read_bytes() == hub_files[pf.path]
    assert any(r for _, r in hub.requests if r and r.startswith("bytes=500")), "没发续传的 Range 请求"


def test_服务端不认range也能下完(tmp_path: Path, hub_files: dict[str, bytes]) -> None:
    hub = FakeHub(hub_files, honor_range=False)
    hub.cut_after = 300
    src = _source(hub_files)
    pf = download.plan(_client(hub), src, hub.sha, src.files)[0]
    download.fetch_one(_client(hub), src, hub.sha, pf, tmp_path / pf.path, log=lambda _m: None)
    assert (tmp_path / pf.path).read_bytes() == hub_files[pf.path]


def test_校验不过就报错_反例(tmp_path: Path, hub_files: dict[str, bytes]) -> None:
    hub = FakeHub(hub_files)
    src = _source(hub_files)
    pf = download.plan(_client(hub), src, hub.sha, src.files)[0]
    hub.corrupt.add(pf.path)
    with pytest.raises(download.DownloadError, match="校验失败"):
        download.fetch_one(_client(hub), src, hub.sha, pf, tmp_path / pf.path, log=lambda _m: None)
    assert not (tmp_path / pf.path).exists(), "校验不过的文件不能留在磁盘上"
    assert not (tmp_path / (pf.path + ".part")).exists()


def test_远端少文件就报错_反例(hub_files: dict[str, bytes]) -> None:
    hub = FakeHub(hub_files)
    src = _source(hub_files)
    missing = DatasetSource(
        key="fake", repo_id="org/fake", license="Apache-2.0", files=(RemoteFile("flat/nope.parquet", 1),)
    )
    with pytest.raises(download.DownloadError, match="没有 flat/nope.parquet"):
        download.plan(_client(hub), missing, hub.sha, missing.files)


def test_目录满页就报错_反例() -> None:
    files = {f"flat/f{i}.parquet": b"x" for i in range(1000)}
    hub = FakeHub(files)
    src = _source(files)
    with pytest.raises(download.DownloadError, match="没列全"):
        download.plan(_client(hub), src, hub.sha, src.files[:1])


def test_dry_run只出清单(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {p.path: b"x" * 10 for p in YAMBDA.selected(include_optional=False)}
    hub = FakeHub(files)
    monkeypatch.setitem(download.SOURCES, "yambda", _source_like(YAMBDA, files))
    manifest = download.download(
        "yambda", tmp_path, client=_client(hub), dry_run=True, log=lambda _m: None
    )
    assert manifest["revision_sha"] == hub.sha
    assert not list(tmp_path.iterdir()), "dry_run 不该落地任何文件"


def _source_like(src: DatasetSource, files: dict[str, bytes]) -> DatasetSource:
    return DatasetSource(
        key=src.key,
        repo_id=src.repo_id,
        license=src.license,
        files=tuple(RemoteFile(p, len(b)) for p, b in files.items()),
    )


def test_verify对账(tmp_path: Path, hub_files: dict[str, bytes]) -> None:
    hub = FakeHub(hub_files)
    monkey = _source_like(YAMBDA, hub_files)
    download.SOURCES["fake-verify"] = monkey
    try:
        download.download("fake-verify", tmp_path, client=_client(hub), log=lambda _m: None)
    finally:
        del download.SOURCES["fake-verify"]
    raw = tmp_path / monkey.key
    assert download.verify(raw) == []
    target = raw / next(iter(hub_files))
    target.write_bytes(b"short")
    problems = download.verify(raw)
    assert problems and "大小" in problems[0]


# ---------------------------------------------------------------- 周表


def test_周指纹认出重复周() -> None:
    week = np.array([0, 0, 1, 1, 2, 2])
    keys = [np.array([1, 2, 1, 2, 9, 8]), np.array([5, 6, 5, 6, 1, 2])]
    fp = week_fingerprints(week, keys, 3)
    assert duplicate_weeks(fp) == [(0, 1)], "第 0 周和第 1 周内容一样，应该被认出来"
    assert duplicate_weeks(fp[:1] + fp[2:]) == []


def test_周指纹与行序无关() -> None:
    order = np.array([0, 1, 2, 3])
    week = np.zeros(4, dtype=int)
    keys = [np.array([7, 3, 5, 1])]
    a = week_fingerprints(week, [keys[0][order]], 1)
    b = week_fingerprints(week, [keys[0][order[::-1]]], 1)
    assert a == b


def test_分块指纹合并等于整块() -> None:
    rng = np.random.default_rng(0)
    week = rng.integers(0, 4, size=200)
    key = rng.integers(0, 50, size=200)
    whole = week_fingerprints(week, [key], 4)
    parts = [week_fingerprints(week[:80], [key[:80]], 4), week_fingerprints(week[80:], [key[80:]], 4)]
    assert merge_fingerprints(parts) == whole


def test_占比列和为一且溢出归到最后一格() -> None:
    codes = np.array([0, 1, 7, 99])
    groups = np.array([0, 0, 0, 0])
    m = shares(codes, groups, 1, 8)
    assert m.shape == (1, 8)
    assert m.sum() == pytest.approx(1.0)
    assert m[0, 7] == pytest.approx(0.5), "超出 n_codes 的取值要落进最后一格，不能丢"


def test_中间表不接受重复的用户周_反例(tmp_path: Path) -> None:
    cols = [WeeklyColumn("n_x", transform="log1p", group="count")]
    frame = pd.DataFrame({"user_id": ["0000000001"] * 2, "week": [0, 0], "n_x": [1.0, 2.0]})
    with pytest.raises(WeeklyError):
        write_store(tmp_path, dataset="fake", columns=cols, frames=[frame], n_weeks=1, checks={}, source=None)


def test_读中间表越界就报错_反例(tmp_path: Path) -> None:
    cols = [WeeklyColumn("n_x", transform="log1p", group="count")]
    frame = pd.DataFrame({"user_id": ["0000000001"], "week": [0], "n_x": [1.0]})
    write_store(tmp_path, dataset="fake", columns=cols, frames=[frame], n_weeks=2, checks={}, source=None)
    store = WeeklyStore.open(tmp_path)
    with pytest.raises(WeeklyError, match="只有周"):
        store.read(0, 2, purpose="features", why="测试")
    assert store.reads == [], "报错的读取不该进登记"


# ---------------------------------------------------------------- 时间戳


@pytest.mark.parametrize("max_raw, spu", [(300 * 86400, 1), (300 * 86400 // 5, 5)])
def test_时间戳单位判定(max_raw: int, spu: int) -> None:
    """同样约 300 天的跨度，按秒存和按 5 秒格存，最大值差 5 倍，单位能分出来。"""
    from adapters.yambda.land import detect_timestamp_unit

    unit = detect_timestamp_unit(max_raw, "auto")
    assert unit.seconds_per_unit == spu
    assert 200 <= unit.span_days <= 400


def test_时间戳单位判不出来就报错_反例() -> None:
    from adapters.yambda.land import detect_timestamp_unit

    with pytest.raises(WeeklyError, match="都不在"):
        detect_timestamp_unit(10, "auto")  # 10 秒的跨度，两种解释都不像 11 个月
    assert detect_timestamp_unit(10, "seconds").seconds_per_unit == 1, "命令行指定了就按指定的来"


def test_原始文件没按用户时间排序就报错_反例() -> None:
    from adapters.yambda.land import aggregate_chunk

    df = pd.DataFrame(
        {
            "uid": [1, 1],
            "item_id": [1, 2],
            "timestamp": [100, 50],
            "is_organic": [1, 1],
            "event_type": ["listen", "listen"],
            "played_ratio_pct": [90, 90],
            "track_length_seconds": [100, 100],
        }
    )
    with pytest.raises(WeeklyError, match="升序"):
        aggregate_chunk(df, seconds_per_unit=1, week_offset=0)


# ---------------------------------------------------------------- split


def test_划分盐与面板的三把盐不同() -> None:
    from panel_io import hashing

    assert split.SPLIT_SALT not in set(hashing.SALTS.values())


def test_划分稳定且比例接近() -> None:
    users = np.array([f"{i:010d}" for i in range(20_000)], dtype=object)
    a = split.assign(users, "yambda")
    b = split.assign(users, "yambda")
    assert (a == b).all(), "同样的用户两次划分必须一样"
    frac = float((a == "test").mean())
    assert abs(frac - split.TEST_SHARE) < 0.02
    other = split.assign(users, "vk_lsvd")
    assert float((a == other).mean()) < 0.95, "两个数据集的划分不该是同一套"


# ---------------------------------------------------------------- 锚点与面板


def test_锁箱锚点要显式解锁_反例(tmp_path: Path) -> None:
    from adapters.build_panel import main

    locked = [a.name for a in anchors.ANCHORS if a.role == "locked"]
    assert locked, "方案里有锁箱锚点，这个测试才有意义"
    with pytest.raises(SystemExit, match="allow-locked"):
        main(["yambda", "--weekly", str(tmp_path), "--out", str(tmp_path), "--anchor", locked[0]])


@pytest.fixture(scope="module")
def sample_weekly(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """造样本、落两份周表。整模块共用一份，省掉重复的几秒。"""
    root = tmp_path_factory.mktemp("adapters")
    raw, weekly, short = root / "raw", root / "weekly", root / "short"
    # Yambda 的周数照真实跨度（约 11 个月）来，时间戳单位才判得出；VK 要够 B03 的标签窗口
    sample.yambda_sample(raw, n_users=400, n_weeks=45, seed=0)
    sample.vk_sample(raw, n_users=400, n_weeks=26, seed=0)
    from adapters.land import land

    land("yambda", raw / "yambda", weekly, log=lambda _m: None)
    land("vk_lsvd", raw / "vk_lsvd", weekly, log=lambda _m: None)
    # 另落一份只有 20 周的，给「周数不够」那条反例用。跨度短，单位得显式指定
    sample.yambda_sample(root / "raw-short", n_users=40, n_weeks=20, seed=4)
    land("yambda", root / "raw-short" / "yambda", short, timestamp_unit="seconds", log=lambda _m: None)
    return {
        "yambda": weekly / "yambda",
        "vk_lsvd": weekly / "vk_lsvd",
        "yambda_short": short / "yambda",
    }


def test_落地核对结果(sample_weekly: dict[str, Path]) -> None:
    store = WeeklyStore.open(sample_weekly["yambda"])
    checks = store.meta["checks"]
    assert checks["duplicate_weeks"] == []
    assert checks["timestamp"]["rows_not_multiple_of_5s"] == 0
    assert store.n_weeks == 45
    vk = WeeklyStore.open(sample_weekly["vk_lsvd"])
    assert vk.meta["checks"]["rows_without_item_metadata"] == 0
    assert vk.n_weeks == 26
    short = WeeklyStore.open(sample_weekly["yambda_short"])
    assert short.meta["checks"]["timestamp"]["seconds_per_unit"] == 1


@pytest.mark.parametrize("dataset, anchor", [("yambda", "A01"), ("vk_lsvd", "B01")])
def test_端到端出面板并过校验(sample_weekly: dict[str, Path], tmp_path: Path, dataset: str, anchor: str) -> None:
    """周表 → 面板 → `panel_io.validate` 全过 → 经 `UsageLedger` 读回。"""
    store = WeeklyStore.open(sample_weekly[dataset])
    spec = anchors.get_anchor(dataset, anchor)
    summary = panel.build_panel(store, spec, tmp_path, log=lambda _m: None)
    out = tmp_path / dataset / anchor
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["contract_version"] == panel.CONTRACT_VERSION
    assert meta["period_unit"] == "week"
    assert meta["n_periods"] == spec.n_periods
    assert "backfilled" in meta and meta["fitted"] == []
    assert summary["read_back"]["users"] == summary["users"]
    # 每人正好 P 行，缺席周 present=0 且数值列为 0
    feats = pd.concat(
        [pd.read_parquet(p) for p in sorted((out / "features").glob("*.parquet"))], ignore_index=True
    )
    assert (feats.groupby("user_id").size() == spec.n_periods).all()
    absent = feats[feats["present"] == 0]
    numeric = [c["name"] for c in meta["columns"] if c["kind"] == "numeric"]
    if len(absent):
        assert float(np.abs(absent[numeric].to_numpy()).max()) == 0.0
        for c in (c for c in meta["columns"] if c["kind"] == "enum"):
            assert (absent[c["name"]] == c["n_values"]).all()
    # 应评用户 = test 且有标签
    labels = pd.read_parquet(out / "labels.parquet")
    for task in panel.TASKS:
        ev = pd.read_parquet(out / "eval_users" / f"{task}.parquet")["user_id"]
        want = labels.loc[(labels["split"] == "test") & labels[task].notna(), "user_id"]
        assert sorted(ev) == sorted(want)
    # 读取登记落了盘，而且每一条都在窗口里
    reads = json.loads((out / panel.READS_FILE).read_text(encoding="utf-8"))
    assert reads and all(r["purpose"] in ("features", "labels", "population") for r in reads)
    assert any(r["purpose"] == "labels" for r in reads)


def test_特征读过了截止期就报错_反例(sample_weekly: dict[str, Path]) -> None:
    """01 §9 的反例：特征窗口之外的那一周，不能以特征的名义读进来。"""
    store = WeeklyStore.open(sample_weekly["yambda"])
    spec = anchors.get_anchor("yambda", "A01")
    store.read(spec.feature_start, spec.feature_end + 1, purpose="features", why="故意越界")
    with pytest.raises(panel.PanelBuildError, match="§9"):
        panel.assert_reads(store, spec)


def test_标签读到窗口外就报错_反例(sample_weekly: dict[str, Path]) -> None:
    store = WeeklyStore.open(sample_weekly["yambda"])
    spec = anchors.get_anchor("yambda", "A01")
    store.read(spec.feature_end, spec.label_end, purpose="labels", why="故意把锚点周也当标签读")
    with pytest.raises(panel.PanelBuildError, match="§9"):
        panel.assert_reads(store, spec)


def test_周数不够就报错_反例(sample_weekly: dict[str, Path], tmp_path: Path) -> None:
    """这份中间表只有 20 周，A04 的标签窗口要到第 42 周：宁可报错，不许悄悄截断。"""
    store = WeeklyStore.open(sample_weekly["yambda_short"])
    spec = anchors.get_anchor("yambda", "A04")
    with pytest.raises(panel.PanelBuildError, match="不截断"):
        panel.build_panel(store, spec, tmp_path, log=lambda _m: None)


def test_已有面板不覆盖_反例(sample_weekly: dict[str, Path], tmp_path: Path) -> None:
    store = WeeklyStore.open(sample_weekly["yambda"])
    spec = anchors.get_anchor("yambda", "A01")
    panel.build_panel(store, spec, tmp_path, log=lambda _m: None)
    with pytest.raises(panel.PanelBuildError, match="overwrite"):
        panel.build_panel(WeeklyStore.open(sample_weekly["yambda"]), spec, tmp_path, log=lambda _m: None)


def test_校验不过就不留半个面板_反例(sample_weekly: dict[str, Path], tmp_path: Path) -> None:
    store = WeeklyStore.open(sample_weekly["yambda"])
    spec = anchors.get_anchor("yambda", "A01")
    from panel_io.validate import Violation

    def always_bad(_path: Path) -> list[Violation]:
        return [Violation("测试", "假装有问题", "test")]

    with pytest.raises(panel.PanelBuildError, match="没通过"):
        panel.build_panel(store, spec, tmp_path, validate=always_bad, log=lambda _m: None)
    assert not (tmp_path / "yambda" / "A01").exists()
    assert not list((tmp_path / "yambda").glob(".*tmp*")), "临时目录要清掉"
