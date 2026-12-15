"""东方财富股吧：只抓公开列表页的标题与发布时间。

设计约束：
- 只读列表页，不需要登录、不碰用户数据
- 单页 80 条，页间 sleep，避免给站点压力
- 页面里内嵌 `var article_list={...}` JSON，比解析 HTML 稳定
- 抓不到就返回已有部分，绝不抛异常拖垮整条流水线

出口 IP（2026-12-01 补充）：

家宽 IP 连着翻十几页就会被东财风控，列表页换成一页「身份核实」：
**HTTP 仍然 200、正文只有 2.8KB、没有 article_list**。它和「今天没人发帖」
长得一模一样，之前的代码直接 `break` 掉，于是日志里连一行都不打印，看板
只是安静地少了个分项——11-22 到 11-30 就是这样丢了 9 天里 8 天的数据。

所以现在：
1. 认出验证页就抛 `GubaBlocked`，让上层打日志，不再静默；
2. 默认出口改成 VPS（ssh 上去跑 curl），换一个没被风控的 IP，直连只作回退；
3. 出口选择可用环境变量覆盖：GUBA_TRANSPORT=auto|ssh|direct。
"""
from __future__ import annotations

import json
import os
import random
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

BASE_URL = "https://guba.eastmoney.com/list,{code},f_{page}.html"
DEFAULT_CODE = "zssh000001"          # 上证指数吧

USER_AGENTS = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.2.1 Safari/605.1.15",
)

ARTICLE_RE = re.compile(r"var\s+article_list\s*=\s*(\{.*?\});", re.S)

# 风控验证页的特征：标题「身份核实」，js 里有 fd_guba_validate
CAPTCHA_MARKERS = ("身份核实", "fd_guba_validate")

COLUMNS = ["post_id", "title", "publish_time", "user", "clicks", "comments"]

# VPS 出口（见 handoffs/交接-VPS与代理.md），只在被风控时才真正用到。
# 地址不写死：这是公开仓库，出现真实 IP 会把它和本人绑定。
SSH_HOST = (os.environ.get("GUBA_SSH_HOST") or "").strip()
SSH_KEY = os.environ.get("GUBA_SSH_KEY", "~/.ssh/okxbot_vps")
TRANSPORT = (os.environ.get("GUBA_TRANSPORT") or "auto").strip().lower()
# 第三个出口：Fastlink（HK）。跟家宽、VPS 都不是同一个 IP，谁能过就用谁
PROXY = os.environ.get("GUBA_PROXY", "http://127.0.0.1:7890")
# ssh 连接复用用的 socket，放在 %C（连接哈希）上，多个进程互不打架
_CONTROL_PATH = os.environ.get(
    "GUBA_SSH_CONTROL", str(Path.home() / ".ssh" / "cm-guba-%C"))


class GubaError(RuntimeError):
    """抓取失败的基类。partial 里是「翻到一半被抓」时已经拿到的帖子。"""

    def __init__(self, message: str, partial: Optional[pd.DataFrame] = None,
                 page: int = 0):
        super().__init__(message)
        self.partial = partial if partial is not None else pd.DataFrame(columns=COLUMNS)
        self.page = page


class GubaBlocked(GubaError):
    """被东财风控拦到「身份核实」页（通常是出口 IP 请求太密）。"""


class GubaUnavailable(GubaError):
    """所有出口都拿不到页面（网络不通 / ssh 失败）。"""


# ---------------- 出口 ----------------
def _ssh_ready() -> bool:
    if not shutil.which("ssh"):
        return False
    key = Path(SSH_KEY).expanduser()
    return key.is_file() and os.access(key, os.R_OK)


def _get_direct(url: str, headers: Dict[str, str], timeout: int) -> str:
    import requests

    response = requests.get(url, headers=headers, timeout=timeout)
    response.encoding = "utf-8"
    if response.status_code != 200:
        raise GubaUnavailable(f"HTTP {response.status_code}")
    return response.text


def _get_ssh(url: str, headers: Dict[str, str], timeout: int) -> str:
    """在 VPS 上跑 curl 取页面：家宽 IP 被风控时换出口。"""
    if not SSH_HOST:
        raise GubaUnavailable(
            "未配置 GUBA_SSH_HOST，ssh 出口不可用"
            "（写到 ~/.config/a-share-dashboard/env）")
    # ssh 会把后面的参数拼成一条命令交给远端 shell，所以必须自己加引号，
    # 否则 header 里的 `;` `*` 会被远端 shell 拆开（Accept 头就踩过这个坑）。
    remote = " ".join(shlex.quote(arg) for arg in [
        "curl", "-sS", "--fail", "--compressed", "--max-time", str(timeout),
    ] + [
        token for name, value in headers.items()
        for token in ("-H", f"{name}: {value}")
    ] + [url])

    args = [
        "ssh", "-i", str(Path(SSH_KEY).expanduser()),
        "-o", "BatchMode=yes",                # 绝不弹密码/指纹提示
        "-o", "ConnectTimeout=10",
        "-o", "StrictHostKeyChecking=accept-new",
        # 抓一天要十几页 = 十几次 ssh。每次重新握手，在跨境链路上任何一个包
        # 丢了就整轮失败（2026-12-02 第 4 页就因为握手超时挂掉）。
        # ControlMaster 让第一页建立连接、后面复用同一个 TCP。
        "-o", "ControlMaster=auto",
        "-o", f"ControlPath={_CONTROL_PATH}",
        "-o", "ControlPersist=180",
        SSH_HOST, remote,
    ]

    last_error = "未知错误"
    for attempt in range(2):                 # 复用连接也会遇到抖动，重试一次
        try:
            proc = subprocess.run(args, capture_output=True, text=True,
                                  timeout=timeout + 20)
        except (OSError, subprocess.SubprocessError) as exc:
            last_error = f"ssh 调用失败: {type(exc).__name__}"
        else:
            if proc.returncode == 0:
                text = proc.stdout
                # ssh 理论上可能混进 MOTD，拿不到页面骨架就当作失败
                if "article_list" in text or _looks_blocked(text):
                    return text
                last_error = "VPS 返回的不是股吧列表页"
            else:
                detail = (proc.stderr or "").strip().splitlines()
                last_error = detail[-1] if detail else f"curl exit {proc.returncode}"
        time.sleep(1.2 * (attempt + 1))
    raise GubaUnavailable(last_error)


def _get_proxy(url: str, headers: Dict[str, str], timeout: int) -> str:
    """走本机代理（Fastlink / HK）：和家宽、VPS 都是不同的出口 IP。"""
    import requests

    response = requests.get(url, headers=headers, timeout=timeout,
                            proxies={"http": PROXY, "https": PROXY})
    response.encoding = "utf-8"
    if response.status_code != 200:
        raise GubaUnavailable(f"HTTP {response.status_code}")
    return response.text


def _looks_blocked(text: str) -> bool:
    return any(marker in text for marker in CAPTCHA_MARKERS)


def _transports(force: Optional[str] = None) -> List[Tuple[str, object]]:
    mode = (force or TRANSPORT or "auto").strip().lower()
    if mode == "direct":
        return [("直连", _get_direct)]
    if mode == "proxy":
        return [("代理", _get_proxy)]
    if mode == "ssh":
        return [("VPS", _get_ssh)] if _ssh_ready() else []
    # auto：VPS → 直连 → 本机代理，换成不同的 IP 再试；ssh 不可用（比如
    # GitHub Actions）就跳过 VPS。第一个成功的出口会被提到最前复用。
    out: List[Tuple[str, object]] = []
    if _ssh_ready():
        out.append(("VPS", _get_ssh))
    out.append(("直连", _get_direct))
    if PROXY:
        out.append(("代理", _get_proxy))
    return out


def _fetch_page(url: str, headers: Dict[str, str],
                getters: Sequence[Tuple[str, object]],
                timeout: int) -> Tuple[str, str]:
    """依次试出口，返回 (正文, 成功的出口名)。验证页也算失败。"""
    blocked: List[str] = []
    errors: List[str] = []
    for name, get in getters:
        try:
            text = get(url, headers, timeout)          # type: ignore[operator]
        except GubaUnavailable as exc:
            errors.append(f"{name}: {exc}")
            continue
        except Exception as exc:                     # noqa: BLE001
            # 代理拒绝、连接超时、证书错误……这些都不该炸掉整轮抓取。
            # 2026-12-01 就是 Fastlink 没启动，requests 抛 ProxyError 直接
            # 把已经抓到的 30 页全废了（那条路径原本只捕 GubaUnavailable）。
            errors.append(f"{name}: {type(exc).__name__}")
            continue
        if _looks_blocked(text):
            blocked.append(name)
            errors.append(f"{name}: 身份核实")
            continue
        return text, name
    if blocked and len(blocked) == len(getters):
        raise GubaBlocked(f"东方财富要求身份核实（出口：{'、'.join(blocked)}）")
    raise GubaUnavailable("；".join(errors) or "没有可用出口")


# ---------------- 解析 ----------------
def _parse_page(text: str) -> list:
    match = ARTICLE_RE.search(text)
    if not match:
        return []
    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError:
        return []
    return data.get("re") or []


def _to_frame(posts: list) -> pd.DataFrame:
    rows = []
    for post in posts:
        title = (post.get("post_title") or "").strip()
        publish = (post.get("post_publish_time") or "").strip()
        if not title or not publish:
            continue
        rows.append({
            "post_id": post.get("post_id"),
            "title": title,
            "publish_time": publish,
            "user": post.get("user_nickname") or "",
            "clicks": post.get("post_click_count") or 0,
            "comments": post.get("post_comment_count") or 0,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def _concat(frames: List[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates(subset=["post_id"]).reset_index(drop=True)
    result["publish_date"] = result["publish_time"].str.slice(0, 10)
    return result


def fetch_posts(code: str = DEFAULT_CODE,
                target_date: Optional[str] = None,
                max_pages: int = 40,
                delay: float = 0.4,
                timeout: int = 15,
                verbose: bool = False,
                transport: Optional[str] = None) -> pd.DataFrame:
    """抓取列表页。target_date 形如 2026-10-19，用于决定何时停止翻页。

    被风控/没出口时抛 GubaBlocked / GubaUnavailable，异常对象里带已抓到的部分。
    """
    getters = _transports(transport)
    if not getters:
        raise GubaUnavailable("没有可用出口：ssh 不可用，且 GUBA_TRANSPORT=ssh")

    frames: List[pd.DataFrame] = []
    page = 0
    headers = {
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        "Referer": "https://guba.eastmoney.com/",
    }

    try:
        for page in range(1, max_pages + 1):
            url = BASE_URL.format(code=code, page=page)
            request_headers = dict(headers, **{"User-Agent": random.choice(USER_AGENTS)})
            text, used = _fetch_page(url, request_headers, getters, timeout)
            if getters and getters[0][0] != used:
                # 成功的出口提到最前，后面的页面就不用每次重试坏出口
                getters = sorted(getters, key=lambda item: item[0] != used)

            posts_raw = _parse_page(text)
            frame = _to_frame(posts_raw)
            if frame.empty:
                # 有 article_list 但没有帖子：东财从 2026-12-14 起对匿名翻页封顶
                # 5 页（第 6 页返回 re=[]），一天只能拿到 ~400 条。
                if verbose:
                    why = ("站点只给匿名翻到第 5 页" if not posts_raw
                           else "页面结构可能变了")
                    print(f"    - 股吧第 {page} 页没有帖子（{why}），到此为止")
                break
            frames.append(frame)

            if verbose:
                print(f"    第 {page} 页 {len(frame)} 条（{used}）")

            # 整页都早于目标日期 → 已经翻过头了
            if target_date:
                dates = frame["publish_time"].str.slice(0, 10)
                if (dates < target_date).all():
                    break

            time.sleep(delay * random.uniform(0.85, 1.5))
    except GubaError as exc:
        exc.partial = _concat(frames)
        exc.page = exc.page or page
        raise

    return _concat(frames)


def filter_by_date(frame: pd.DataFrame, date: str) -> pd.DataFrame:
    if frame.empty or "publish_date" not in frame.columns:
        return frame
    return frame[frame["publish_date"] == date].reset_index(drop=True)
