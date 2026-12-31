"""
audio-tools — ModelScope 匿名下载（v4 模型分发渠道）

v4 约定：各应用使用官方引擎与官方模型，模型权重一律从 ModelScope 匿名下载
（公开仓库，免登录、免 token，请求不携带任何认证头），落盘到工程目录
models/ 下（以仓库名命名）；用户也可事先手工放置同结构目录。本模块只负责
下载与定位，不做任何推理：

1. 文件清单：GET /api/v1/models/<repo>/repo/files?Revision=<rev>&Recursive=true，
   公开仓库匿名可访问。
2. 单文件：GET /models/<repo>/resolve/<rev>/<path>；LFS 大文件会 302 到对象
   存储，标准库自动跟随重定向。下载先写 <目标>.part，支持 Range 断点续传，
   完成后原子改名；文件大小与清单不符则删除重下。
3. 本地优先：目标文件已存在且大小与清单一致则直接跳过，不发起网络请求。
4. 端点默认 https://modelscope.cn，可用环境变量 MODELSCOPE_ENDPOINT 覆盖。
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request

# 直连失败/超时的重试次数与单块读取超时（秒）
_RETRIES = 3
_TIMEOUT = 60
_CHUNK = 1024 * 1024          # 1 MB 流式块
_LOG_INTERVAL = 128 * 1024 * 1024  # 大文件每 128 MB 记一条进度


def _endpoint() -> str:
    return (os.environ.get("MODELSCOPE_ENDPOINT") or "https://modelscope.cn").rstrip("/")


def _request(url: str, headers: dict | None = None):
    req = urllib.request.Request(url, headers=headers or {})
    return urllib.request.urlopen(req, timeout=_TIMEOUT)


def list_repo_files(repo_id: str, revision: str = "master") -> list[dict]:
    """列出 ModelScope 仓库的全部文件（匿名）：[{path, size}, ...]。"""
    url = "{}/api/v1/models/{}/repo/files?Revision={}&Recursive=true".format(
        _endpoint(), urllib.parse.quote(repo_id), urllib.parse.quote(revision))
    with _request(url) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("Code") != 200:
        raise ValueError(
            "ModelScope 文件清单获取失败（%s）: %s" % (repo_id, data.get("Message")))
    files = []
    for item in data.get("Data", {}).get("Files", []):
        if item.get("Type") == "blob":
            files.append({"path": item["Path"], "size": int(item.get("Size", 0))})
    return files


def _resolve_url(repo_id: str, path: str, revision: str) -> str:
    quoted = "/".join(urllib.parse.quote(seg) for seg in path.split("/"))
    return "{}/models/{}/resolve/{}/{}".format(
        _endpoint(), urllib.parse.quote(repo_id),
        urllib.parse.quote(revision), quoted)


def download_file(repo_id: str, path: str, local_path: str,
                  revision: str = "master",
                  expected_size: int = 0,
                  logger: logging.Logger | None = None) -> str:
    """下载仓库内单个文件到 local_path（.part 断点续传 + 原子改名）。"""
    url = _resolve_url(repo_id, path, revision)
    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
    part = local_path + ".part"
    last_error: Exception | None = None

    for attempt in range(1, _RETRIES + 1):
        resume_from = os.path.getsize(part) if os.path.isfile(part) else 0
        headers = {"Range": "bytes=%d-" % resume_from} if resume_from else {}
        try:
            with _request(url, headers) as resp:
                status = resp.getcode()
                if status == 200:
                    # 服务端不支持续传（或未带 Range）：从头下载
                    resume_from = 0
                total = expected_size
                if total <= 0:
                    length = resp.headers.get("Content-Length")
                    if length:
                        total = resume_from + int(length)
                done = resume_from
                last_logged = done
                with open(part, "ab" if resume_from else "wb") as fh:
                    while True:
                        chunk = resp.read(_CHUNK)
                        if not chunk:
                            break
                        fh.write(chunk)
                        done += len(chunk)
                        if (logger and total > _LOG_INTERVAL
                                and done - last_logged >= _LOG_INTERVAL):
                            last_logged = done
                            logger.info("    %s: %.0f MB / %.0f MB …",
                                        path, done / 1048576, total / 1048576)
            actual = os.path.getsize(part)
            if expected_size and actual != expected_size:
                raise IOError("大小不符（期望 %d，实际 %d）" % (expected_size, actual))
            os.replace(part, local_path)
            return local_path
        except Exception as exc:  # 网络/大小异常：保留 .part，续传重试
            last_error = exc
            if logger and attempt < _RETRIES:
                logger.warning("    下载 %s 失败（第 %d 次）: %s，续传重试 …",
                               path, attempt, exc)
    raise RuntimeError("ModelScope 下载 %s/%s 失败: %s"
                       % (repo_id, path, last_error))


def snapshot_download(repo_id: str, local_dir: str, revision: str = "master",
                      logger: logging.Logger | None = None) -> str:
    """下载整个 ModelScope 仓库到 local_dir（本地优先，逐文件跳过已完成的）。

    返回 local_dir 绝对路径。清单与本地大小一致的文件不发起网络请求。
    """
    if logger is None:
        logger = logging.getLogger("omni")
    local_dir = os.path.abspath(local_dir)
    files = list_repo_files(repo_id, revision)
    if not files:
        raise ValueError("ModelScope 仓库 %s 文件清单为空" % repo_id)

    total = sum(f["size"] for f in files)
    todo = [f for f in files
            if not (os.path.isfile(os.path.join(local_dir, f["path"]))
                    and os.path.getsize(os.path.join(local_dir, f["path"])) == f["size"])]
    if not todo:
        logger.info("本地已有完整模型，跳过下载: %s → %s", repo_id, local_dir)
        return local_dir

    done_bytes = total - sum(f["size"] for f in todo)
    logger.info("从 ModelScope 下载 %s（%d 个文件，%.1f GB；本地已有 %.1f GB）…",
                repo_id, len(todo), total / 1073741824, done_bytes / 1073741824)
    started = time.time()
    for item in todo:
        target = os.path.join(local_dir, item["path"])
        if os.path.isfile(target):
            os.remove(target)  # 大小不符的旧文件：删除后完整重下
        logger.info("  下载 %s（%.1f MB）…", item["path"], item["size"] / 1048576)
        download_file(repo_id, item["path"], target, revision,
                      expected_size=item["size"], logger=logger)
    elapsed = time.time() - started
    logger.info("ModelScope 下载完成: %s（%.1f GB，%.0f 秒）",
                repo_id, sum(f["size"] for f in todo) / 1073741824, elapsed)
    return local_dir