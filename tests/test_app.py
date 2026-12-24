import sys

import pytest
from textual.widgets import Button, Input, ListView, Static

from llamamgr.app import LlamaMgrApp, TemplateFormScreen
from llamamgr.config import Config, Template, build_argv, load_config, save_config

GLIMMER_CMD = (
    './llama-server -m /m/Claude-Glimmer-1.5-30B-NVFP4.gguf '
    '--alias "Claude-Glimmer-1.5-30B" -c 1048576 -ngl 999 -fa on'
)


@pytest.fixture
def seeded_config(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setenv("LLAMAMGR_CONFIG", str(path))
    cfg = Config(engine_path=sys.executable)  # 可执行文件，满足校验
    cfg.templates["demo"] = Template(name="demo", model="/m/demo.gguf", ctx_size=8192)
    save_config(cfg, path)
    return path


@pytest.mark.asyncio
async def test_app_mounts_and_lists_templates(seeded_config, monkeypatch):
    # 真机上可能有 llama-server 在跑：禁止 mount 时接管，保持 STOPPED 预期
    import llamamgr.process as proc_mod

    async def _no_adopt(self, *args, **kwargs):
        return False

    monkeypatch.setattr(proc_mod.ServerManager, "adopt", _no_adopt)
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        lst = app.query_one("#template-list", ListView)
        assert len(list(lst.children)) == 1
        assert "STOPPED" in str(app.query_one("#status", Static).content)
        await pilot.press("q")


@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_engine_path_dialog_submit(tmp_path, monkeypatch):
    # 空配置首启自动弹引擎路径窗；Enter 提交应写回配置（回归：App 层 enter 曾抢占）
    from llamamgr.app import EnginePathScreen

    path = tmp_path / "config.json"
    monkeypatch.setenv("LLAMAMGR_CONFIG", str(path))
    save_config(Config(engine_path=""), path)
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert isinstance(app.screen, EnginePathScreen)
        app.screen.query_one("#engine-input", Input).value = sys.executable
        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, EnginePathScreen)
        assert load_config().engine_path == sys.executable
        await pilot.press("q")


@pytest.mark.asyncio
async def test_engine_path_cancel_button(tmp_path, monkeypatch):
    # 取消按钮必须能关闭弹窗（回归：#cancel 漏绑 Button.Pressed）
    from textual.widgets import Button

    from llamamgr.app import EnginePathScreen

    path = tmp_path / "config.json"
    monkeypatch.setenv("LLAMAMGR_CONFIG", str(path))
    save_config(Config(engine_path=""), path)
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert isinstance(app.screen, EnginePathScreen)
        app.screen.query_one("#cancel", Button).press()
        await pilot.pause()
        assert not isinstance(app.screen, EnginePathScreen)
        assert load_config().engine_path == ""
        await pilot.press("q")


@pytest.mark.asyncio
async def test_import_tab_derives_name_from_alias(seeded_config):
    # 名称栏已粘入整条命令时，Tab 拆解后名称应派生自 --alias，而非整条命令
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        app.screen.query_one("#f-name", Input).value = GLIMMER_CMD
        imp = app.screen.query_one("#f-import", Input)
        imp.value = GLIMMER_CMD
        imp.focus()
        await pilot.press("tab")
        await pilot.pause()
        assert app.screen.query_one("#f-name", Input).value == "Claude-Glimmer-1.5-30B"
        assert app.screen.query_one("#f-ctx", Input).value == "1048576"
        await pilot.press("escape")
        await pilot.press("q")


@pytest.mark.asyncio
async def test_new_template_via_form(seeded_config):
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        assert isinstance(app.screen, TemplateFormScreen)
        app.screen.query_one("#f-name", Input).value = "new-one"
        app.screen.query_one("#f-model", Input).value = "/m/new.gguf"
        app.screen.query_one("#f-ctx", Input).value = "16384"
        await pilot.press("ctrl+s")
        await pilot.pause()
        cfg = load_config(seeded_config)
        assert cfg.templates["new-one"].model == "/m/new.gguf"
        assert cfg.templates["new-one"].ctx_size == 16384
        await pilot.press("q")


@pytest.mark.asyncio
async def test_import_tab_fills_form(seeded_config):
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        imp = app.screen.query_one("#f-import", Input)
        imp.value = "./llama-server -m /m/qwen.gguf -c 16384 -ctk q8_0 -ctv q8_0 -ngl 99"
        imp.focus()
        await pilot.press("tab")
        await pilot.pause()
        assert app.screen.query_one("#f-model", Input).value == "/m/qwen.gguf"
        assert app.screen.query_one("#f-ctx", Input).value == "16384"
        assert app.screen.query_one("#f-ctk", Input).value == "q8_0"
        assert app.screen.query_one("#f-ngl", Input).value == "99"
        await pilot.press("escape")
        await pilot.press("q")


@pytest.mark.asyncio
async def test_import_then_save_keeps_options(seeded_config):
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        imp = app.screen.query_one("#f-import", Input)
        imp.value = (
            'llama-server -m /m/glimmer.gguf --mmproj /m/mmproj.gguf -md /m/dflash.gguf '
            '--spec-type draft-dflash2 --temp 1.0 --top-p 0.95 --alias Glimmer -b 2048 '
            '-c 1048576 -ngl 999 -fa on --fit off'
        )
        imp.focus()
        await pilot.press("tab")
        await pilot.pause()
        app.screen.query_one("#f-name", Input).value = "glimmer"
        await pilot.press("ctrl+s")
        await pilot.pause()
        tpl = load_config().templates["glimmer"]
        assert tpl.options["mmproj"] == "/m/mmproj.gguf"
        assert tpl.options["spec_type"] == "draft-dflash2"
        assert tpl.options["temp"] == "1.0"
        assert tpl.options["top_p"] == "0.95"
        assert tpl.options["fit"] == "off"
        assert tpl.alias == "Glimmer"
        assert tpl.batch_size == 2048
        assert tpl.flash_attn is True
        await pilot.press("q")


@pytest.mark.asyncio
async def test_form_buttons_visible_on_small_screen(seeded_config):
    app = LlamaMgrApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        save = app.screen.query_one("#save", Button)
        cancel = app.screen.query_one("#cancel", Button)
        assert save.region.bottom <= 24, save.region
        assert cancel.region.bottom <= 24, cancel.region
        await pilot.press("escape")
        await pilot.press("q")


@pytest.mark.asyncio
async def test_import_shows_noncore_in_extra_box(seeded_config):
    # 导入后非表单参数（--ple 等）应出现在额外参数栏，而不是只藏在内存 options 里
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        imp = app.screen.query_one("#f-import", Input)
        imp.value = (
            "llama-server -m /m/x.gguf --ple /m/x-00002-of-00004.gguf "
            "-fa on -b 2048 --alias X --temp 1.0"
        )
        imp.focus()
        await pilot.press("tab")
        await pilot.pause()
        extra = app.screen.query_one("#f-extra", Input).value
        assert "--ple /m/x-00002-of-00004.gguf" in extra
        assert "--flash-attn" in extra and "-b 2048" in extra and "--temp 1.0" in extra
        app.screen.query_one("#f-name", Input).value = "x"
        await pilot.press("ctrl+s")
        await pilot.pause()
        tpl = load_config().templates["x"]
        assert tpl.options["ple"] == "/m/x-00002-of-00004.gguf"
        assert tpl.flash_attn is True and tpl.batch_size == 2048
        argv = build_argv("/bin/llama-server", tpl)
        assert "--ple" in argv and "/m/x-00002-of-00004.gguf" in argv
        await pilot.press("q")


@pytest.mark.asyncio
async def test_manual_extra_box_ple_saved(seeded_config):
    # 直接在额外参数栏手填 --ple，保存后应进入 options 并出现在 argv
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        app.screen.query_one("#f-name", Input).value = "manual"
        app.screen.query_one("#f-model", Input).value = "/m/x.gguf"
        app.screen.query_one("#f-extra", Input).value = "--ple /m/x-00002.gguf -b 1024"
        await pilot.press("ctrl+s")
        await pilot.pause()
        tpl = load_config().templates["manual"]
        assert tpl.options["ple"] == "/m/x-00002.gguf"
        assert tpl.batch_size == 1024
        argv = build_argv("/bin/llama-server", tpl)
        assert argv[argv.index("--ple") + 1] == "/m/x-00002.gguf"
        await pilot.press("q")


@pytest.mark.asyncio
async def test_theme_change_persisted(seeded_config):
    # ^p 面板切换主题后写回配置
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.theme = "textual-light"
        await pilot.pause()
        assert load_config().theme == "textual-light"
        await pilot.press("q")


@pytest.mark.asyncio
async def test_theme_restored_on_startup(seeded_config):
    cfg = load_config()
    cfg.theme = "textual-light"
    save_config(cfg)
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.theme == "textual-light"
        await pilot.press("q")


@pytest.mark.asyncio
async def test_copy_logs_key(seeded_config):
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.manager.logs.append("line one")
        app.manager.logs.append("line two")
        await pilot.press("l")
        await pilot.pause()
        assert app._clipboard == "line one\nline two"
        await pilot.press("q")


@pytest.mark.asyncio
async def test_export_logs_key(seeded_config, tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMAMGR_LOG_DIR", str(tmp_path / "logs"))
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.manager.logs.append("exported line")
        await pilot.press("x")
        await pilot.pause()
        files = list((tmp_path / "logs").glob("*.log"))
        assert len(files) == 1
        assert files[0].read_text(encoding="utf-8") == "exported line\n"
        await pilot.press("q")


@pytest.mark.asyncio
async def test_copy_logs_button(seeded_config):
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.manager.logs.append("via button")
        await pilot.click("#copy-logs")
        await pilot.pause()
        assert app._clipboard == "via button"
        await pilot.press("q")


@pytest.mark.asyncio
async def test_status_shows_mmproj_and_draft_model(seeded_config, monkeypatch):
    # 模拟服务运行中：status() 只看 _proc，手动置位即可验证面板渲染
    cfg = load_config()
    tpl = cfg.templates["demo"]
    tpl.options = {
        "mmproj": "/home/models/glimmer/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        "spec_draft_model": "/home/models/glimmer/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf",
        "spec_type": "draft-dflash2",
    }
    tpl.ctx_size = 1048576
    tpl.gpu_layers = 999
    tpl.cache_type_k = "q8_0"
    tpl.cache_type_v = "q8_0"
    save_config(cfg)

    import llamamgr.process as process_mod

    class _FakeProc:
        pid = 4242
        returncode = None

    def _fake_status(self):
        st = process_mod.Status()
        st.running = True
        st.pid = 4242
        st.started_at = 0.0
        st.template_name = "demo"
        return st

    monkeypatch.setattr(process_mod.ServerManager, "status", _fake_status)
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        text = str(app.query_one("#status", Static).content)
        assert "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf" in text
        assert "dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf" in text
        assert "draft-dflash2" in text
        assert "1048576" in text
        assert "q8_0" in text
        await pilot.press("q")


@pytest.mark.asyncio
async def test_duplicate_template_legal_name(seeded_config):
    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("down")  # ListView 初始无高亮，先落到首项
        await pilot.press("c")
        await pilot.pause()
        assert "demo-copy" in load_config().templates
        await pilot.press("q")


@pytest.mark.asyncio
async def test_quit_screen_escape_keeps_running(seeded_config, monkeypatch):
    from llamamgr.app import QuitScreen

    seen = {}

    def _on_choice(choice):
        seen["choice"] = choice

    app = LlamaMgrApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(QuitScreen(), _on_choice)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert seen["choice"] == "keep"
        await pilot.press("q")
