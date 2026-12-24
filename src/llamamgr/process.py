"""llama-server 进程托管：asyncio 子进程、日志环形缓冲、psutil 状态采样。

与 TUI 解耦：日志通过回调（on_log）推送给界面；界面不直接碰 subprocess。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import psutil

from .config import Template, build_argv

LOG_LIMIT = 2000  # 环形缓冲上限，防止内存泄漏
STOP_GRACE = 10.0  # SIGTERM 后等待秒数，超时 SIGKILL


@dataclass
class Status:
    running: bool = False
    pid: int | None = None
    template_name: str = ""
    started_at: float = 0.0
    rss_bytes: int = 0
    cpu_percent: float = 0.0

    @property
    def uptime(self) -> float:
        return time.time() - self.started_at if self.running and self.started_at else 0.0


def format_uptime(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def format_bytes(n: int) -> str:
    if n <= 0:
        return "-"
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TiB"


class ServerManager:
    """单实例托管：同一时间只跑一个 llama-server。"""

    def __init__(self, on_log: Callable[[str], None] | None = None):
        self.on_log = on_log
        self.logs: deque[str] = deque(maxlen=LOG_LIMIT)
        self._proc: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task | None = None
        self._template: Template | None = None
        self._started_at = 0.0
        self._lock = asyncio.Lock()  # 串行化 start/stop，防止并发越过 running 守卫
        self._ps: psutil.Process | None = None  # 按 pid 缓存：cpu_percent 需两次采样基线

    # -- 状态 -------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    @property
    def template(self) -> Template | None:
        return self._template

    def status(self) -> Status:
        st = Status()
        if not self.running:
            return st
        assert self._proc is not None
        st.running = True
        st.pid = self._proc.pid
        st.started_at = self._started_at
        st.template_name = self._template.name if self._template else ""
        try:
            if self._ps is None or self._ps.pid != self._proc.pid:
                self._ps = psutil.Process(self._proc.pid)
            st.rss_bytes = self._ps.memory_info().rss
            st.cpu_percent = self._ps.cpu_percent()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            self._ps = None
            st.running = False
        return st

    # -- 生命周期 ---------------------------------------------------------
    async def start(self, engine_path: str, tpl: Template, schema=None) -> None:
        async with self._lock:
            if self.running:
                raise RuntimeError("已有服务在运行，请先停止")
            argv = build_argv(engine_path, tpl, schema)
            self._proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,  # 合并到同一流，避免交错丢失
            )
            self._template = tpl
            self._started_at = time.time()
            self._ps = None  # 新进程重置 CPU 采样基线
            self._reader = asyncio.create_task(self._drain_logs(self._proc))

    async def stop(self, grace: float = STOP_GRACE) -> None:
        async with self._lock:
            await self._stop_locked(grace)

    async def _stop_locked(self, grace: float) -> None:
        if self._proc is None or self._proc.returncode is not None:
            if self._reader is not None:
                await asyncio.gather(self._reader, return_exceptions=True)
                self._reader = None
            self._proc = None
            self._template = None
            return
        try:
            self._proc.terminate()  # SIGTERM
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(self._proc.wait(), timeout=grace)
        except asyncio.TimeoutError:
            self._proc.kill()  # SIGKILL
            await self._proc.wait()
        if self._reader:
            await asyncio.gather(self._reader, return_exceptions=True)
            self._reader = None
        self._proc = None
        self._template = None

    async def _drain_logs(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout is not None
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode(errors="replace").rstrip("\n")
            self.logs.append(line)
            if self.on_log:
                try:
                    self.on_log(line)
                except Exception:
                    logging.getLogger(__name__).debug("日志回调失败", exc_info=True)
        await proc.wait()
        if self._proc is proc:  # 旧 reader 收尾时不要抹掉新进程状态
            self._proc = None
            self._template = None
