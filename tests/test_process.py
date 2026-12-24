import asyncio
import sys

import pytest

from llamamgr.config import Template
from llamamgr.process import ServerManager, format_bytes, format_uptime

FAKE_ENGINE = sys.executable  # 用 python 进程冒充 llama-server


@pytest.fixture
def fake_tpl():
    # python -c 脚本经 extra 注入：打印一行日志后睡眠
    return Template(
        name="fake",
        extra="-c \"import time,sys; print('llama_model_load: loaded 65 layers', flush=True); print('server listening on 127.0.0.1:8080', flush=True); time.sleep(30)\"",
    )


def _patched_argv(monkeypatch, script):
    """让 build_argv 返回 [python, -c, script]。"""
    import llamamgr.process as proc_mod

    monkeypatch.setattr(
        proc_mod, "build_argv", lambda engine, tpl, schema=None: [FAKE_ENGINE, "-c", script]
    )


@pytest.mark.asyncio
async def test_start_logs_and_stop(monkeypatch):
    script = (
        "import time; print('hello-log', flush=True); "
        "print('eval time = 1.2 ms', flush=True); time.sleep(30)"
    )
    _patched_argv(monkeypatch, script)
    seen: list[str] = []
    mgr = ServerManager(on_log=seen.append)
    await mgr.start(FAKE_ENGINE, Template(name="fake"))
    try:
        assert mgr.running
        st = mgr.status()
        assert st.running and st.pid and st.rss_bytes > 0
        for _ in range(50):
            if len(seen) >= 2:
                break
            await asyncio.sleep(0.1)
        assert "hello-log" in seen
        assert len(mgr.logs) >= 2
    finally:
        await mgr.stop(grace=2)
    assert not mgr.running
    assert mgr.template is None


@pytest.mark.asyncio
async def test_start_twice_rejected(monkeypatch):
    _patched_argv(monkeypatch, "import time; time.sleep(30)")
    mgr = ServerManager()
    await mgr.start(FAKE_ENGINE, Template(name="fake"))
    try:
        with pytest.raises(RuntimeError):
            await mgr.start(FAKE_ENGINE, Template(name="fake"))
    finally:
        await mgr.stop(grace=2)


def test_formatters():
    assert format_uptime(3661) == "01:01:01"
    assert format_uptime(0) == "00:00:00"
    assert format_bytes(0) == "-"
    assert format_bytes(2048).endswith("KiB")
    assert "GiB" in format_bytes(3 * 1024**3)


@pytest.mark.asyncio
async def test_double_start_rejected_and_stop(tmp_path):
    # 用一个长睡脚本当假引擎：第一次 start 成功，第二次必须被锁守卫拒绝
    fake = tmp_path / "fake-server"
    fake.write_text("#!/bin/sh\nsleep 30\n")
    fake.chmod(0o755)
    mgr = ServerManager()
    tpl = Template(name="t", model="/m/x.gguf")
    await mgr.start(str(fake), tpl)
    assert mgr.running
    with pytest.raises(RuntimeError):
        await mgr.start(str(fake), tpl)
    await mgr.stop()
    assert not mgr.running


@pytest.mark.asyncio
async def test_adopt_external_server_and_stop(tmp_path):
    fake = tmp_path / "llama-server"
    fake.write_text("#!/bin/sh\n sleep 120\n")
    fake.chmod(0o755)
    ext = await asyncio.create_subprocess_exec(
        str(fake), "--model", "/m/x.gguf", "--port", "8123"
    )
    try:
        mgr = ServerManager()
        tpl = Template(name="adopted", model="/m/x.gguf", port=8123)
        assert await mgr.adopt(str(fake), {"adopted": tpl})
        st = mgr.status()
        assert st.running and st.adopted and st.pid == ext.pid
        assert st.template_name == "adopted"  # 按 --model 匹配回模板
        assert mgr.template is tpl
        # 已接管时再次接管 / 启动应被拒绝
        assert not await mgr.adopt(str(fake), {"adopted": tpl})
        await mgr.stop(grace=2)
        assert not mgr.running
        assert mgr.template is None
        await asyncio.wait_for(ext.wait(), timeout=5)
    finally:
        if ext.returncode is None:
            ext.kill()
            await ext.wait()


@pytest.mark.asyncio
async def test_adopt_no_server(tmp_path, monkeypatch):
    # 真机上可能真有 llama-server 在跑：mock 进程列表为空，测'无可接管'分支
    import psutil

    monkeypatch.setattr(psutil, "process_iter", lambda *a, **k: iter(()))
    mgr = ServerManager()
    assert not await mgr.adopt(str(tmp_path / "llama-server"), {})
    assert not mgr.running


def test_status_caches_psutil_process(monkeypatch):
    import psutil

    mgr = ServerManager()
    mgr._proc = type("P", (), {"pid": 999999, "returncode": None})()  # type: ignore[assignment]
    mgr._template = Template(name="t")

    created = []

    class _FakePs:
        def __init__(self, pid):
            created.append(pid)
            self.pid = pid

        def memory_info(self):
            return type("MI", (), {"rss": 1024})()

        def cpu_percent(self, interval=None):
            return 1.5

    monkeypatch.setattr(psutil, "Process", _FakePs)
    mgr.status()
    mgr.status()
    assert created == [999999]  # 第二次复用缓存，不新建
