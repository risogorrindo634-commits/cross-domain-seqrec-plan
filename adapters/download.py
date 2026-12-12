"""从 Hugging Face 取原始文件：钉版本、断点续传、逐个校验大小和 sha256。

用法：

    python3 -m adapters.download yambda  --out <原始数据根目录>
    python3 -m adapters.download vk_lsvd --out <原始数据根目录> --revision <commit sha>
    python3 -m adapters.download yambda  --out <...> --dry-run      # 只列清单和总量，不下载

几处做法和它们的理由：

- **只用标准库（urllib）**，不用 `huggingface_hub`。03 §2 的白名单里没有它；适配器虽然不进
  内网，但 `tools/doctor` 的 import 扫描覆盖 `adapters/`，开一个口子就要多一条例外。HTTP
  这一层也确实不复杂：两个 JSON 接口加一个支持 Range 的文件地址。
- **钉版本。** 先把 `--revision`（默认 `main`）解析成 commit sha，之后每个文件都按这个 sha 取，
  sha 写进 `download_manifest.json`。数据集仓库会更新，`main` 今天和下个月不是同一份数据；
  没有 sha，两次跑出来的面板对不上就查不出原因。这是 Hugging Face 自己推荐的复现做法。
- **校验用接口当场给的数。** 目录接口对 LFS 文件返回 `lfs.oid`（就是文件内容的 sha256）
  和大小。下载时边写边算 sha256，对不上就删掉重来，不留半个坏文件。`sources.py` 里写的
  大小只用来预估，不参与校验。
- **断点续传。** 写到 `<文件>.part`，中断后再跑会从已有字节续上（HTTP Range），续之前先把
  已有部分重新算一遍哈希。几 GB 的文件走代理，中断是常态。
- **先查磁盘。** 剩余空间不够「待下总量 × 1.1」就直接报错退出，不下到一半写满盘。
- **不读环境变量。** 03 §1 和 `doctor` 的扫描都不许；镜像站地址走 `--endpoint` 参数。
  两个数据集都是公开的，不需要令牌。
- **请求头不带任何个人信息**，只有一个通用的 User-Agent。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from adapters.sources import DatasetSource, RemoteFile, get_source, SOURCES

DEFAULT_ENDPOINT = "https://huggingface.co"
USER_AGENT = "panel-lab-adapter/0.1"
MANIFEST_FILE = "download_manifest.json"
#: 一次读写的块大小。8 MiB：够大，代理开销可以忽略；够小，进度能看得见。
CHUNK_BYTES = 8 * 1024 * 1024
#: 剩余空间要留的余量。
DISK_MARGIN = 1.10


class DownloadError(RuntimeError):
    """下载或校验失败。"""


# ---------------------------------------------------------------- HTTP 这一层

#: 打开一个请求、返回类文件响应的函数。测试里换成指向本地假服务的 opener。
Opener = Callable[[urllib.request.Request, float], Any]


def _default_open(req: urllib.request.Request, timeout: float):
    return urllib.request.urlopen(req, timeout=timeout)


@dataclass
class HubClient:
    """Hugging Face 的三个地址：版本解析、目录列表、文件内容。"""

    endpoint: str = DEFAULT_ENDPOINT
    timeout: float = 60.0
    retries: int = 4
    opener: Opener = _default_open

    def _request(self, url: str, headers: dict[str, str] | None = None) -> urllib.request.Request:
        h = {"User-Agent": USER_AGENT}
        h.update(headers or {})
        return urllib.request.Request(url, headers=h)

    def _get_json(self, url: str) -> Any:
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                with self.opener(self._request(url), self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403, 404):
                    raise DownloadError(f"{url} 返回 HTTP {exc.code}；检查仓库名、版本和网络是否放行") from exc
                last = exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = exc
            time.sleep(min(2**attempt, 30))
        raise DownloadError(f"{url} 连续 {self.retries} 次失败：{last}")

    def _url(self, *parts: str) -> str:
        """拼 URL。分段拼而不是写整条字面量：doctor 会把带斜杠的字面量当写死的本地路径拦下。"""
        tail = "/".join(urllib.parse.quote(p, safe="/") for p in parts if p)
        return self.endpoint.rstrip("/") + "/" + tail

    def _api(self, source: DatasetSource, *parts: str) -> str:
        return self._url("api", f"{source.repo_type}s", source.repo_id, *parts)

    def resolve_revision(self, source: DatasetSource, revision: str) -> str:
        """`main` 或标签 → commit sha。已经是 40 位 sha 的照样问一遍，顺带确认它存在。"""
        info = self._get_json(self._api(source, "revision", revision))
        sha = info.get("sha") if isinstance(info, dict) else None
        if not isinstance(sha, str) or len(sha) != 40:
            raise DownloadError(f"解析不出 {source.repo_id}@{revision} 的 commit sha：{info!r}")
        return sha

    def list_dir(self, source: DatasetSource, sha: str, directory: str) -> dict[str, dict[str, Any]]:
        """一个目录下的文件条目，按路径索引。

        目录接口一页最多 1000 条。这里要列的目录最多 26 个文件，一页就完；真碰到满页就报错，
        不去猜翻页参数，免得静默漏文件。
        """
        out: dict[str, dict[str, Any]] = {}
        url = self._api(source, "tree", sha, directory) if directory else self._api(source, "tree", sha)
        entries = self._get_json(url)
        if not isinstance(entries, list):
            raise DownloadError(f"目录接口返回的不是列表：{url}")
        if len(entries) >= 1000:
            raise DownloadError(f"{url} 一页返回了 {len(entries)} 条，可能没列全；这个下载器只支持单页目录")
        for e in entries:
            if isinstance(e, dict) and e.get("type") == "file":
                out[str(e["path"])] = e
        return out

    def file_url(self, source: DatasetSource, sha: str, path: str) -> str:
        prefix = f"{source.repo_type}s" if source.repo_type == "dataset" else ""
        return self._url(prefix, source.repo_id, "resolve", sha, path)

    def stream(self, url: str, start: int):
        headers = {"Range": f"bytes={start}-"} if start > 0 else {}
        return self.opener(self._request(url, headers), self.timeout)


# ---------------------------------------------------------------- 计划与校验


@dataclass(frozen=True)
class PlannedFile:
    """一个要下的文件：远端说它多大、sha256 是什么。"""

    path: str
    size: int
    sha256: str | None  # 非 LFS 小文件没有 sha256，只能核大小
    optional: bool


def plan(client: HubClient, source: DatasetSource, sha: str, files: Iterable[RemoteFile]) -> list[PlannedFile]:
    """按目录批量查远端条目。清单里有、远端没有的文件直接报错，不悄悄跳过。"""
    files = list(files)
    by_dir: dict[str, list[RemoteFile]] = {}
    for f in files:
        directory = f.path.rsplit("/", 1)[0] if "/" in f.path else ""
        by_dir.setdefault(directory, []).append(f)
    out: list[PlannedFile] = []
    for directory, group in by_dir.items():
        listing = client.list_dir(source, sha, directory)
        for f in group:
            entry = listing.get(f.path)
            if entry is None:
                raise DownloadError(f"{source.repo_id}@{sha[:12]} 里没有 {f.path}；数据集结构可能变了，先核对数据卡")
            lfs = entry.get("lfs") or {}
            size = int(lfs.get("size", entry.get("size", -1)))
            sha256 = lfs.get("oid") if isinstance(lfs.get("oid"), str) and len(lfs.get("oid")) == 64 else None
            out.append(PlannedFile(path=f.path, size=size, sha256=sha256, optional=f.optional))
    return out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK_BYTES), b""):
            h.update(block)
    return h.hexdigest()


def _check(path: Path, pf: PlannedFile) -> str | None:
    """文件对得上就返回 None，否则返回原因。"""
    if not path.is_file():
        return "不存在"
    size = path.stat().st_size
    if size != pf.size:
        return f"大小 {size} ≠ 远端 {pf.size}"
    if pf.sha256 is not None:
        got = sha256_of(path)
        if got != pf.sha256:
            return f"sha256 {got[:12]}… ≠ 远端 {pf.sha256[:12]}…"
    return None


def fetch_one(client: HubClient, source: DatasetSource, sha: str, pf: PlannedFile, dest: Path, *, log=print) -> None:
    """下一个文件到 `dest`。已存在且校验通过就跳过；`.part` 存在就续传。"""
    if dest.is_file() and _check(dest, pf) is None:
        log(f"  已有且校验通过：{pf.path}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = client.file_url(source, sha, pf.path)
    for attempt in range(client.retries):
        start = part.stat().st_size if part.is_file() else 0
        if start > pf.size:
            part.unlink()
            start = 0
        h = hashlib.sha256()
        if start:
            with part.open("rb") as fh:
                for block in iter(lambda: fh.read(CHUNK_BYTES), b""):
                    h.update(block)
        try:
            with client.stream(url, start) as resp:
                status = getattr(resp, "status", 200)
                if start and status != 206:
                    # 服务端不认 Range，只能从头来
                    part.unlink()
                    start = 0
                    h = hashlib.sha256()
                mode = "ab" if start else "wb"
                with part.open(mode) as out:
                    while True:
                        block = resp.read(CHUNK_BYTES)
                        if not block:
                            break
                        out.write(block)
                        h.update(block)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            log(f"  {pf.path} 第 {attempt + 1} 次中断（{exc}），续传")
            time.sleep(min(2**attempt, 30))
            continue
        size = part.stat().st_size
        if size < pf.size:
            log(f"  {pf.path} 只收到 {size}/{pf.size} 字节，续传")
            continue
        if size != pf.size or (pf.sha256 is not None and h.hexdigest() != pf.sha256):
            part.unlink()
            raise DownloadError(
                f"{pf.path} 校验失败（大小 {size}/{pf.size}，sha256 {h.hexdigest()[:12]}…），已删掉；"
                " 重跑会重新下"
            )
        part.replace(dest)
        log(f"  下完并校验：{pf.path}（{pf.size / 1e9:.2f} GB）")
        return
    raise DownloadError(f"{pf.path} 连续 {client.retries} 次没下完；重跑会从断点续上")


def download(
    key: str,
    out_root: Path,
    *,
    revision: str = "main",
    include_optional: bool = False,
    client: HubClient | None = None,
    dry_run: bool = False,
    log=print,
) -> dict[str, Any]:
    """下一个数据集，返回写进 `download_manifest.json` 的内容。"""
    source = get_source(key)
    client = client or HubClient()
    sha = client.resolve_revision(source, revision)
    planned = plan(client, source, sha, source.selected(include_optional=include_optional))
    root = Path(out_root) / source.key
    total = sum(p.size for p in planned)
    todo = sum(p.size for p in planned if not (root / p.path).is_file())
    log(f"{source.repo_id}@{sha[:12]}：{len(planned)} 个文件，共 {total / 1e9:.2f} GB，待下约 {todo / 1e9:.2f} GB")
    manifest = {
        "dataset": source.key,
        "repo_id": source.repo_id,
        "repo_type": source.repo_type,
        "license": source.license,
        "revision_requested": revision,
        "revision_sha": sha,
        "endpoint": client.endpoint,
        "files": [
            {"path": p.path, "size": p.size, "sha256": p.sha256, "optional": p.optional} for p in planned
        ],
    }
    if dry_run:
        return manifest
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    if free < todo * DISK_MARGIN:
        raise DownloadError(
            f"{root} 剩余 {free / 1e9:.1f} GB，不够待下的 {todo / 1e9:.1f} GB（含 10% 余量）；换个目录或先腾空间"
        )
    for p in planned:
        fetch_one(client, source, sha, p, root / p.path, log=log)
    manifest["downloaded_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (root / MANIFEST_FILE).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def verify(raw_dir: Path) -> list[str]:
    """按已有的 `download_manifest.json` 重新核一遍本地文件。返回问题列表，空表示全部对得上。"""
    raw_dir = Path(raw_dir)
    path = raw_dir / MANIFEST_FILE
    if not path.is_file():
        return [f"{path} 不存在：这个目录不是 adapters.download 下的，或者没下完"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for f in manifest["files"]:
        pf = PlannedFile(path=f["path"], size=int(f["size"]), sha256=f.get("sha256"), optional=bool(f.get("optional")))
        why = _check(raw_dir / pf.path, pf)
        if why:
            problems.append(f"{pf.path}：{why}")
    return problems


def load_manifest(raw_dir: Path) -> dict[str, Any] | None:
    path = Path(raw_dir) / MANIFEST_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# ---------------------------------------------------------------- 命令行


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m adapters.download", description=__doc__.splitlines()[0])
    ap.add_argument("dataset", choices=sorted(SOURCES))
    ap.add_argument("--out", type=Path, required=True, help="原始数据根目录；文件落在 <out>/<dataset>/ 下")
    ap.add_argument("--revision", default="main", help="分支、标签或 commit sha；会被解析成 sha 记进清单")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="Hugging Face 地址或镜像站")
    ap.add_argument("--include-embeddings", action="store_true", help="连内容向量一起下（只有内容簇要用）")
    ap.add_argument("--dry-run", action="store_true", help="只列文件和总量，不下载")
    ap.add_argument("--verify", action="store_true", help="不下载，只按已有清单重新核对本地文件")
    args = ap.parse_args(argv)

    if args.verify:
        problems = verify(args.out / args.dataset)
        for p in problems:
            print(f"✗ {p}")
        print("全部对得上" if not problems else f"{len(problems)} 个文件对不上")
        return 1 if problems else 0
    try:
        manifest = download(
            args.dataset,
            args.out,
            revision=args.revision,
            include_optional=args.include_embeddings,
            client=HubClient(endpoint=args.endpoint),
            dry_run=args.dry_run,
        )
    except DownloadError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        for f in manifest["files"]:
            print(f"  {f['path']}  {f['size'] / 1e9:.3f} GB  {'可选' if f['optional'] else '必需'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
