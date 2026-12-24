"""llama-server 进程托管：asyncio 子进程、日志环形缓冲、psutil 状态采样。

与 TUI 解耦：日志通过回调（on_log）推送给界面；界面不直接碰 subprocess。
"""

from __future__ import annotations

import asyncio
import logging
import os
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
    adopted: bool = False  # 接管的后台进程（非本进程拉起，无 stdout 句柄）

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


def _is_llama_server(cmdline: list[str], engine_path: str | None) -> bool:
    """按 cmdline 判断是否为 llama-server（含 taskset 前缀与 shebang 包装）。"""
    tokens = cmdline
    if tokens and os.path.basename(tokens[0]) in ("taskset", "nice"):
        tokens = tokens[1:]
    if not tokens:
        return False
    # 直接二进制，或解释器包装脚本（shebang 时 cmdline[0] 是 sh/python，脚本名在后面）
    for tok in tokens[:3]:
        if os.path.basename(tok) in ("llama-server", "llama-server.exe"):
            return True
    if engine_path:
        try:
            target = os.path.realpath(engine_path)
            return any(os.path.realpath(t) == target for t in tokens[:3])
        except OSError:
            return False
    return False


def _arg_value(cmdline: list[str], *flags: str) -> str | None:
    """提取 --flag value / --flag=value / -f value 形式的参数值。"""
    for i, tok in enumerate(cmdline):
        for flag in flags:
            if tok == flag and i + 1 < len(cmdline):
                return cmdline[i + 1]
            if tok.startswith(flag + "="):
                return tok[len(flag) + 1:]
    return None


def _match_template(cmdline: list[str], templates: dict[str, Template] | None) -> Template | None:
    """按 --model（必要时 --port）把外部进程匹配回模板。"""
    if not templates:
        return None
    model = _arg_value(cmdline, "--model", "-m")
    if not model:
        return None
    candidates = [t for t in templates.values() if t.model == model]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        port = _arg_value(cmdline, "--port", "-p")
        if port:
            for t in candidates:
                if str(t.port or 8080) == port:
                    return t
    return candidates[0] if candidates else None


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
        self._adopted_pid: int | None = None  # 接管的外部 llama-server（keep 后孤儿）
        self._adopted_create_time: float | None = None  # 防 pid 复用误判

    def _clear_adopted(self) -> None:
        self._adopted_pid = None
        self._adopted_create_time = None
        self._ps = None

    def _adopted_alive(self) -> bool:
        if self._adopted_pid is None:
            return False
        try:
            p = psutil.Process(self._adopted_pid)
            if p.status() == psutil.STATUS_ZOMBIE or not p.is_running():
                self._clear_adopted()
                return False
            if self._adopted_create_time is not None:
                try:
                    if abs(p.create_time() - self._adopted_create_time) > 1.0:
                        self._clear_adopted()  # pid 被复用，不是当初那个进程
                        return False
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    self._clear_adopted()
                    return False
            return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            self._clear_adopted()
            return False

    # -- 状态 -------------------------------------------------------------
    @property
    def running(self) -> bool:
        if self._proc is not None and self._proc.returncode is None:
            return True
        return self._adopted_alive()

    @property
    def template(self) -> Template | None:
        return self._template

    def _sample(self, st: Status, pid: int) -> bool:
        """psutil 采样内存/CPU；进程已消失返回 False。"""
        try:
            if self._ps is None or self._ps.pid != pid:
                self._ps = psutil.Process(pid)
            st.rss_bytes = self._ps.memory_info().rss
            st.cpu_percent = self._ps.cpu_percent()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            self._ps = None
            return False
        return True

    def status(self) -> Status:
        st = Status()
        if self._proc is not None and self._proc.returncode is None:
            st.running = True
            st.pid = self._proc.pid
            st.started_at = self._started_at
            st.template_name = self._template.name if self._template else ""
            if not self._sample(st, self._proc.pid):
                st.running = False
            return st
        if self._adopted_alive():
            assert self._adopted_pid is not None
            st.running = True
            st.adopted = True
            st.pid = self._adopted_pid
            st.started_at = self._adopted_create_time or 0.0
            st.template_name = self._template.name if self._template else ""
            if not self._sample(st, self._adopted_pid):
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
            if self._adopted_pid is not None:
                await self._stop_adopted_locked(grace)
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

    async def _stop_adopted_locked(self, grace: float) -> None:
        pid = self._adopted_pid
        if pid is None:
            return
        try:
            p = psutil.Process(pid)
            if self._adopted_create_time is not None:
                try:
                    if abs(p.create_time() - self._adopted_create_time) > 1.0:
                        self._clear_adopted()  # pid 已复用，绝不误杀
                        return
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    self._clear_adopted()
                    return
            p.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            self._clear_adopted()
            return
        try:
            p.wait(timeout=grace)
        except psutil.TimeoutExpired:
            try:
                p.kill()
                p.wait(timeout=5)
            except (psutil.NoSuchProcess, psutil.TimeoutExpired):
                pass
        except psutil.NoSuchProcess:
            pass
        self._clear_adopted()
        self._template = None

    # -- 接管外部进程 -----------------------------------------------------
    async def adopt(
        self, engine_path: str | None = None, templates: dict[str, Template] | None = None
    ) -> bool:
        """扫描并接管已在跑的 llama-server（退出 keep 后遗留的孤儿进程）。

        按 cmdline 识别 llama-server（或与配置引擎路径一致），取最新启动的；
        再按 --model/--port 匹配模板。已有托管进程时不接管。返回是否接管成功。
        """
        async with self._lock:
            if self.running:
                return False
            best: tuple[float, int, list[str]] | None = None
            for proc in psutil.process_iter(["pid", "cmdline", "create_time"]):
                try:
                    cmdline = proc.info.get("cmdline") or []
                    pid = proc.info["pid"]
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
                if not cmdline or pid == os.getpid() or not _is_llama_server(cmdline, engine_path):
                    continue
                create_time = proc.info.get("create_time") or 0.0
                if best is None or create_time > best[0]:
                    best = (create_time, pid, list(cmdline))
            if best is None:
                return False
            create_time, pid, cmdline = best
            self._adopted_pid = pid
            self._adopted_create_time = create_time
            self._ps = None
            self._template = _match_template(cmdline, templates)
            return True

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
