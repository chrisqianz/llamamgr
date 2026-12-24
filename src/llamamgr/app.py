"""Textual 分栏 TUI：左模板列表、右状态 + 实时日志；表单/弹窗为 ModalScreen。"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import cast

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Center, Horizontal, ScrollableContainer, Vertical
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    RichLog,
    Static,
)

from .config import (
    Template,
    _is_valid_name,
    export_logs,
    load_config,
    parse_command,
    render_noncore,
    save_config,
    validate_engine_path,
)
from .process import LOG_LIMIT, ServerManager, format_bytes, format_uptime
from .schema import diff_schemas, schema_for, sync_from_engine

CSS = """
#main { layout: horizontal; height: 1fr; }
#templates-panel { width: 42%; border: solid $primary; }
#right { width: 1fr; layout: vertical; }
#status-panel { height: 16; border: solid $primary; }
#logs-panel { height: 1fr; border: solid $primary; }
#log-actions { height: 3; }
#log-actions Button { margin: 0 1; }
#status { padding: 1 2; }
.screen { align: center middle; background: $background 60%; }
.dialog { width: 76; max-width: 100%; height: auto; max-height: 95%; border: thick $primary; padding: 1 2; background: $surface; }
#form-fields { height: 1fr; max-height: 28; overflow-y: auto; }
.dialog.wide { width: 96; }
.form-grid { layout: horizontal; }
.form-grid .field { width: 1fr; padding-right: 1; }
.form-grid .field.half { width: 50%; }
.field { margin-bottom: 1; }
.field Label { color: $text-muted; }
.buttons { layout: horizontal; margin-top: 1; align: center middle; }
.buttons Button { margin: 0 1; }
"""

_HIGHLIGHT_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bERROR\b|\berror\b"), "bold red"),
    (re.compile(r"\bWARN\b|\bwarning\b", re.IGNORECASE), "yellow"),
    (re.compile(r"\bINFO\b"), "green"),
    (re.compile(r"eval time|eval:.*t/s|prompt eval", re.IGNORECASE), "cyan"),
    (re.compile(r"200 OK"), "bold green"),
    (re.compile(r"listening on"), "bold green"),
]


def highlight_line(line: str) -> Text:
    text = Text(line)
    for rx, style in _HIGHLIGHT_RULES:
        for m in rx.finditer(line):
            text.stylize(style, m.start(), m.end())
    return text


class EnginePathScreen(ModalScreen[str]):
    """设置 llama-server 可执行文件路径（首次启动 / 按 p）。"""

    BINDINGS = [Binding("escape", "cancel", "取消")]

    def __init__(self, current: str = ""):
        super().__init__()
        self._current = current

    def compose(self) -> ComposeResult:
        with Center(), Vertical(classes="dialog"):
            yield Label("引擎路径 (llama-server)")
            yield Input(
                id="engine-input", value=self._current, placeholder="/opt/llama.cpp/build/bin/llama-server"
            )
            with Horizontal(classes="buttons"):
                yield Button("确定", id="ok", variant="primary")
                yield Button("取消", id="cancel")

    def on_mount(self) -> None:
        self.query_one("#engine-input", Input).focus()

    @on(Button.Pressed, "#ok")
    def _ok(self) -> None:
        self._submit()

    @on(Input.Submitted, "#engine-input")
    def _submitted(self, event: Input.Submitted) -> None:
        self._submit()

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    def _submit(self) -> None:
        value = self.query_one("#engine-input", Input).value.strip()
        err = validate_engine_path(value)
        if err:
            self.notify(err, severity="error", timeout=6)
            return
        self.dismiss(value)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ConfirmScreen(ModalScreen[bool]):
    """通用确认弹窗。"""

    BINDINGS = [Binding("escape", "no", "取消")]

    def __init__(self, message: str, yes_label: str = "确认", no_label: str = "取消"):
        super().__init__()
        self._message = message
        self._yes_label = yes_label
        self._no_label = no_label

    def compose(self) -> ComposeResult:
        with Center(), Vertical(classes="dialog"):
            yield Label(self._message)
            with Horizontal(classes="buttons"):
                yield Button(self._yes_label, id="yes", variant="primary")
                yield Button(self._no_label, id="no")

    def on_mount(self) -> None:
        self.query_one("#yes", Button).focus()

    @on(Button.Pressed, "#yes")
    def _yes(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#no")
    def _no(self) -> None:
        self.dismiss(False)

    def action_no(self) -> None:
        self.dismiss(False)


class QuitScreen(ModalScreen[str]):
    """退出时询问：保持后台运行 / 同时终止 llama-server。"""

    BINDINGS = [Binding("escape", "keep", "保持后台运行")]

    def action_keep(self) -> None:
        self.dismiss("keep")

    def compose(self) -> ComposeResult:
        with Center(), Vertical(classes="dialog"):
            yield Label("llama-server 正在运行，退出 llamamgr 时：")
            with Horizontal(classes="buttons"):
                yield Button("保持后台运行", id="keep", variant="primary")
                yield Button("同时终止进程", id="terminate")

    @on(Button.Pressed, "#keep")
    def _keep(self) -> None:
        self.dismiss("keep")

    @on(Button.Pressed, "#terminate")
    def _terminate(self) -> None:
        self.dismiss("terminate")


class SearchScreen(ModalScreen[str]):
    """日志关键词过滤（/）。空提交清除过滤。"""

    BINDINGS = [Binding("escape", "cancel", "取消")]

    def __init__(self, current: str = ""):
        super().__init__()
        self._current = current

    def compose(self) -> ComposeResult:
        with Center(), Vertical(classes="dialog"):
            yield Label("过滤日志（空 = 显示全部）")
            yield Input(id="search-input", value=self._current, placeholder="关键词，如 ERROR / 200 OK")

    def on_mount(self) -> None:
        self.query_one("#search-input", Input).focus()

    @on(Input.Submitted, "#search-input")
    def _submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value.strip())

    def action_cancel(self) -> None:
        self.dismiss(None)


_FIELDS: list[tuple[str, str, str]] = [
    # (input_id, 标签, 模板属性)
    ("f-name", "模板名称 (Name)", "name"),
    ("f-import", "快捷导入：粘贴命令后按 Tab 拆解", "_import"),
    ("f-model", "模型路径 (-m)", "model"),
    ("f-ctx", "上下文长度 (-c)", "ctx_size"),
    ("f-ngl", "GPU 层数 (-ngl)", "gpu_layers"),
    ("f-ctk", "KV Cache K (-ctk)", "cache_type_k"),
    ("f-ctv", "KV Cache V (-ctv)", "cache_type_v"),
    ("f-host", "监听地址 (--host)", "host"),
    ("f-port", "端口 (--port)", "port"),
    ("f-extra", "额外参数 (Extra)", "extra"),
]


class TemplateFormScreen(ModalScreen[tuple[str, Template] | None]):
    """新建/编辑模板：表单 + 粘贴命令 Tab 拆解。返回 ("saved"|"start", tpl) 或 None。"""

    BINDINGS = [
        Binding("ctrl+s", "save", "保存模板"),
        Binding("escape", "cancel", "返回"),
    ]

    def __init__(self, template: Template | None = None):
        super().__init__()
        self._template = template
        self._imported: Template | None = None  # 最近一次 Tab 拆解的模板（非表单字段来源）

    def compose(self) -> ComposeResult:
        tpl = self._template
        title = f"编辑模板：{tpl.name}" if tpl else "新建启动模板"
        with Center(), Vertical(classes="dialog wide"):
            yield Label(title)
            with ScrollableContainer(id="form-fields"):
                for fid, label, attr in _FIELDS:
                    if fid == "f-extra" and tpl is not None:
                        value = render_noncore(schema_for(cast("LlamaMgrApp", self.app).cfg), tpl)
                    else:
                        value = getattr(tpl, attr, "") if tpl and attr != "_import" else ""
                    yield Label(label, classes="field")
                    yield Input(id=fid, value=str(value), classes="field")
            with Horizontal(classes="buttons"):
                yield Button("保存模板 (Ctrl+S)", id="save", variant="primary")
                yield Button("保存并启动", id="save-start")
                yield Button("取消", id="cancel")

    def on_mount(self) -> None:
        # 新建先聚焦导入框：粘贴整条命令落点正确，按 Tab 即拆解
        target = "#f-import" if self._template is None else "#f-name"
        self.query_one(target, Input).focus()

    def on_key(self, event) -> None:
        # 在快捷导入框按 Tab：拆解填充（阻止 Tab 跳焦点）
        if event.key == "tab" and self.focused is not None and self.focused.id == "f-import":
            event.prevent_default()
            event.stop()
            self._do_import()

    def _do_import(self) -> None:
        text = self.query_one("#f-import", Input).value.strip()
        if not text:
            return
        # 名称栏只在是合法单 token 时才采用；整条命令误粘进名称栏时由解析派生
        raw_name = self.query_one("#f-name", Input).value.strip()
        name = raw_name if _is_valid_name(raw_name) else ""
        try:
            parsed = parse_command(text, name=name, schema=schema_for(cast("LlamaMgrApp", self.app).cfg))
        except ValueError as exc:
            self.notify(f"解析失败：{exc}", severity="error")
            return
        self._imported = parsed
        self._fill_from(parsed)
        self.notify("已拆解填充")

    def _fill_from(self, tpl: Template) -> None:
        mapping = {
            "f-name": tpl.name, "f-model": tpl.model, "f-ctx": tpl.ctx_size,
            "f-ngl": tpl.gpu_layers, "f-ctk": tpl.cache_type_k, "f-ctv": tpl.cache_type_v,
            "f-host": tpl.host, "f-port": tpl.port,
            "f-extra": render_noncore(schema_for(cast("LlamaMgrApp", self.app).cfg), tpl),
        }
        for fid, value in mapping.items():
            self.query_one(f"#{fid}", Input).value = str(value) if value else ""

    @on(Button.Pressed, "#save")
    def _save(self) -> None:
        self._finish("saved")

    @on(Button.Pressed, "#save-start")
    def _save_start(self) -> None:
        self._finish("start")

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    def action_save(self) -> None:
        self._finish("saved")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _read_field(self, fid: str, attr: str, cast) -> None:
        raw = self.query_one(f"#{fid}", Input).value.strip()
        if not raw:
            setattr(self._building, attr, cast())  # int→0 / str→""
            return
        try:
            setattr(self._building, attr, cast(raw))
        except ValueError:
            self.notify(f"{attr} 不是合法数值", severity="error")
            raise ValueError(attr)

    def _finish(self, action: str) -> None:
        self._building = Template(name=self.query_one("#f-name", Input).value.strip())
        try:
            self._read_field("f-model", "model", str)
            self._read_field("f-ctx", "ctx_size", int)
            self._read_field("f-ngl", "gpu_layers", int)
            self._read_field("f-ctk", "cache_type_k", str)
            self._read_field("f-ctv", "cache_type_v", str)
            self._read_field("f-host", "host", str)
            self._read_field("f-port", "port", int)
        except ValueError:
            return
        # 额外参数栏是 options/extra/alias/batch/ubatch/parallel/flash_attn 的唯一数据源：
        # 导入与编辑时都先渲染进去，保存时再拆解回填（表单字段为空时核心字段也补）
        extra_text = self.query_one("#f-extra", Input).value.strip()
        try:
            tmp = parse_command(
                "llama-server " + extra_text, schema=schema_for(cast("LlamaMgrApp", self.app).cfg)
            ) if extra_text else Template(name="")
        except ValueError as exc:
            self.notify(f"额外参数解析失败：{exc}", severity="error")
            return
        self._building.options = tmp.options
        self._building.extra = tmp.extra
        for attr in ("alias", "batch_size", "ubatch_size", "parallel", "flash_attn"):
            setattr(self._building, attr, getattr(tmp, attr))
        for attr, empty in (
            ("model", ""), ("ctx_size", 0), ("gpu_layers", 0),
            ("cache_type_k", ""), ("cache_type_v", ""), ("host", ""), ("port", 0),
        ):
            if getattr(self._building, attr) == empty and getattr(tmp, attr) != empty:
                setattr(self._building, attr, getattr(tmp, attr))
        if self._template is not None and not self._building.name:
            self._building.name = self._template.name
        if not self._building.name:
            self.notify("模板名称不能为空", severity="error")
            return
        if not _is_valid_name(self._building.name):
            self.notify("模板名称只能是单个词（不能含空格或路径）", severity="error")
            return
        self.dismiss((action, self._building))


class LlamaMgrApp(App):
    CSS = CSS
    TITLE = "llamamgr"

    BINDINGS = [
        Binding("enter", "start_template", "一键启动/切换"),
        Binding("s", "stop", "停止"),
        Binding("n", "new_template", "新建"),
        Binding("e", "edit_template", "编辑"),
        Binding("d", "delete_template", "删除"),
        Binding("c", "duplicate_template", "复制"),
        Binding("p", "engine_path", "引擎路径"),
        Binding("y", "sync_schema", "同步参数表"),
        Binding("/", "search", "搜索日志"),
        Binding("l", "copy_logs", "复制日志"),
        Binding("x", "export_logs", "导出日志"),
        Binding("q", "quit_app", "退出"),
    ]

    def __init__(self):
        super().__init__()
        self.cfg = load_config()
        self.manager = ServerManager(on_log=self._on_log)
        self._filter = ""

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main"):
            with Vertical(id="templates-panel"):
                yield ListView(id="template-list")
            with Vertical(id="right"):
                with Vertical(id="status-panel"):
                    yield Static(id="status")
                with Vertical(id="logs-panel"):
                    yield RichLog(
                        id="logs", highlight=False, markup=False, auto_scroll=True, max_lines=LOG_LIMIT
                    )
                    with Horizontal(id="log-actions"):
                        yield Button("复制日志", id="copy-logs")
                        yield Button("导出日志", id="export-logs")
        yield Footer()

    def watch_theme(self, old_value: str, new_value: str) -> None:
        # ^p 命令面板切换主题后立即写回配置，退出重进不丢
        if new_value and new_value != self.cfg.theme:
            self.cfg.theme = new_value
            try:
                save_config(self.cfg)
            except OSError:
                pass

    async def on_mount(self) -> None:
        if self.cfg.theme in self.available_themes:
            self.theme = self.cfg.theme
        self.query_one("#templates-panel").border_title = "模板列表 (Templates)"
        self.query_one("#status-panel").border_title = "运行状态 (Status)"
        self.query_one("#logs-panel").border_title = "实时日志 (Live Logs)"
        await self._refresh_templates()
        self._refresh_status()
        self.run_worker(self._adopt_existing(), exclusive=True, group="lifecycle")
        self.set_interval(1.0, self._refresh_status)
        self.query_one("#template-list", ListView).focus()
        if not self.cfg.engine_path:
            self.push_screen(EnginePathScreen(), self._on_engine_path)

    # -- 模板列表 ---------------------------------------------------------
    def _schedule_refresh(self) -> None:
        # exclusive：并发刷新会在 clear/append 间交错，产生重复 tpl-* id
        self.run_worker(self._refresh_templates(), exclusive=True, group="refresh")

    async def _refresh_templates(self) -> None:
        lst = self.query_one("#template-list", ListView)
        current = (
            self.manager.template.name
            if self.manager.running and self.manager.template
            else ""
        )
        await lst.clear()  # 必须 await，否则旧节点未摘除就重复插入同 ID
        # 用序号做 widget id：模板名任意字符都不会触发 BadIdentifier
        for i, name in enumerate(sorted(self.cfg.templates)):
            dot = "●" if name == current else "○"
            await lst.append(ListItem(Label(f"[{dot}] {name}"), id=f"tpl-{i}"))

    def _selected_template(self) -> Template | None:
        lst = self.query_one("#template-list", ListView)
        if lst.highlighted_child is None or lst.highlighted_child.id is None:
            return None
        try:
            index = int(lst.highlighted_child.id.removeprefix("tpl-"))
        except ValueError:
            return None
        names = sorted(self.cfg.templates)
        if 0 <= index < len(names):
            return self.cfg.templates[names[index]]
        return None

    # -- 状态与日志 -------------------------------------------------------
    def _refresh_status(self) -> None:
        st = self.manager.status()
        tpl = st.template_name
        if not st.running:
            text = "[yellow]● STOPPED[/yellow]   未运行任何服务\n[dim]按 Enter 启动选中模板[/dim]"
        else:
            address = f"http://{self._addr(tpl)}"
            template = self.cfg.templates.get(tpl)
            lines = [
                f"[green]● RUNNING[/green]   PID: {st.pid}   运行时间: {format_uptime(st.uptime)}",
                f"地址: {address}   模板: {tpl}",
                *(["[dim]已接管后台进程（上次退出时保持运行）；实时日志不可用[/dim]"] if st.adopted else []),
                f"模型: {self._short_path(template.model) if template and template.model else '-'}",
            ]
            if template is not None:
                mmproj = template.options.get("mmproj")
                if mmproj:
                    lines.append(f"多模态: {self._short_path(mmproj)}")
                draft_model = template.options.get("spec_draft_model")
                if draft_model:
                    draft = f"草稿模型: {self._short_path(draft_model)}"
                    if template.options.get("spec_type"):
                        draft += f"   推测解码: {template.options['spec_type']}"
                    lines.append(draft)
                if template.ctx_size:
                    lines.append(f"上下文: {template.ctx_size}")
                if template.gpu_layers:
                    lines.append(f"GPU 层数: {template.gpu_layers}")
                if template.cache_type_k or template.cache_type_v:
                    lines.append(
                        f"KV 缓存: K={template.cache_type_k or '-'}  V={template.cache_type_v or '-'}"
                    )
            lines.append(f"内存(RSS): {format_bytes(st.rss_bytes)}   CPU: {st.cpu_percent:.1f}%")
            text = "\n".join(lines)
        self.query_one("#status", Static).update(text)

    @staticmethod
    def _short_path(path: str, limit: int = 80) -> str:
        """路径过长时保留文件名，前面用 … 代替，避免挤爆状态面板。"""
        if len(path) <= limit:
            return path
        name = path.rsplit("/", 1)[-1]
        return "…/" + name if len(name) + 2 < limit else name[: limit - 1] + "…"

    def _addr(self, template_name: str) -> str:
        tpl = self.cfg.templates.get(template_name)
        if not tpl:
            return "127.0.0.1:8080"
        return f"{tpl.host or '127.0.0.1'}:{tpl.port or 8080}"

    def _on_log(self, line: str) -> None:
        if self._filter and self._filter.lower() not in line.lower():
            return
        try:
            self.query_one("#logs", RichLog).write(highlight_line(line))
        except Exception:
            logging.getLogger(__name__).debug("日志写入失败：%s", line, exc_info=True)

    def _replay_logs(self) -> None:
        log = self.query_one("#logs", RichLog)
        log.clear()
        for line in self.manager.logs:
            self._on_log(line)

    # -- 启动 / 停止 ------------------------------------------------------
    def _launch(self, tpl: Template) -> None:
        # 统一 lifecycle 分组：start/switch/stop/quit 互斥，防止 stop 后被 switch 重新拉起
        self.run_worker(self._start_inner(tpl), exclusive=True, group="lifecycle")

    async def _start_inner(self, tpl: Template) -> None:
        err = validate_engine_path(self.cfg.engine_path)
        if err:
            self.notify(err, severity="error", timeout=6)
            return
        try:
            await self.manager.start(self.cfg.engine_path, tpl, schema_for(self.cfg))
        except RuntimeError as exc:
            self.notify(f"启动失败：{exc}", severity="error", timeout=6)
            return
        except OSError as exc:
            self.notify(f"引擎启动失败：{exc}", severity="error", timeout=6)
            return
        await self._refresh_templates()
        self.notify(f"已启动：{tpl.name}（PID {self.manager.status().pid}）")

    @on(ListView.Selected, "#template-list")
    def _on_list_selected(self, event: ListView.Selected) -> None:
        self.run_worker(self.action_start_template(), exclusive=True, group="lifecycle")

    async def action_start_template(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        tpl = self._selected_template()
        if tpl is None:
            self.notify("未选择模板", severity="warning")
            return
        if self.manager.running:
            if self.manager.template and self.manager.template.name == tpl.name:
                self.notify("该模板已在运行")
                return
            self.push_screen(
                ConfirmScreen(f"已有服务运行，停止并切换到 {tpl.name}？", "切换", "取消"),
                lambda ok: self._on_switch_confirm(ok, tpl) if ok else None,
            )
            return
        self._launch(tpl)

    def _on_switch_confirm(self, ok: bool | None, tpl: Template) -> None:
        if not ok:
            return
        self.run_worker(self._switch_to(tpl), exclusive=True, group="lifecycle")

    async def _switch_to(self, tpl: Template) -> None:
        await self.manager.stop()
        await self._refresh_templates()
        await self._start_inner(tpl)

    async def _adopt_existing(self) -> None:
        """接管上次退出时选择'保持后台运行'遗留的 llama-server。"""
        if await self.manager.adopt(self.cfg.engine_path, self.cfg.templates):
            await self._refresh_templates()
            self._refresh_status()
            self.notify(f"已接管后台运行的 llama-server（PID {self.manager.status().pid}）")

    async def _stop_inner(self) -> None:
        if not self.manager.running and not await self.manager.adopt(
            self.cfg.engine_path, self.cfg.templates
        ):
            self.notify("没有运行中的服务", severity="warning")
            return
        await self.manager.stop()
        await self._refresh_templates()
        self.notify("已停止")

    def action_stop(self) -> None:
        self.run_worker(self._stop_inner(), exclusive=True, group="lifecycle")

    # -- 模板 CRUD --------------------------------------------------------
    def action_new_template(self) -> None:
        self.push_screen(TemplateFormScreen(), self._on_form_result)

    def action_edit_template(self) -> None:
        tpl = self._selected_template()
        if tpl:
            self.push_screen(TemplateFormScreen(tpl), self._on_form_result)
        else:
            self.notify("未选中模板", severity="warning")

    def action_duplicate_template(self) -> None:
        tpl = self._selected_template()
        if not tpl:
            self.notify("未选中模板", severity="warning")
            return
        base = f"{tpl.name}-copy"
        new_name, n = base, 2
        while new_name in self.cfg.templates:
            new_name, n = f"{base}-{n}", n + 1
        copied = Template(**{**tpl.to_dict(), "name": new_name, "options": dict(tpl.options)})
        self.cfg.templates[new_name] = copied
        save_config(self.cfg)
        self._schedule_refresh()
        self.notify(f"已复制为 {new_name}")

    def action_delete_template(self) -> None:
        tpl = self._selected_template()
        if not tpl:
            self.notify("未选中模板", severity="warning")
            return
        if self.manager.running and self.manager.template and self.manager.template.name == tpl.name:
            self.notify("运行中的模板不能删除", severity="error")
            return
        self.push_screen(
            ConfirmScreen(f"删除模板 {tpl.name}？", "删除", "取消"),
            lambda ok: self._on_delete_confirm(ok, tpl.name),
        )

    def _on_delete_confirm(self, ok: bool | None, name: str) -> None:
        if not ok:
            return
        self.cfg.templates.pop(name, None)
        save_config(self.cfg)
        self._schedule_refresh()
        self.notify(f"已删除 {name}")

    def _on_form_result(self, result) -> None:
        if not result:
            return
        action, tpl = result
        if not tpl.name:
            return
        overwriting = tpl.name in self.cfg.templates
        self.cfg.templates[tpl.name] = tpl
        save_config(self.cfg)
        self._schedule_refresh()
        self.notify(f"已覆盖同名模板 {tpl.name}" if overwriting else f"已保存模板 {tpl.name}")
        if action == "start":
            self._launch(tpl)

    # -- 引擎路径 / 搜索 / 退出 ------------------------------------------
    def action_engine_path(self) -> None:
        self.push_screen(EnginePathScreen(self.cfg.engine_path), self._on_engine_path)

    def _on_engine_path(self, value) -> None:
        if value:
            self.cfg.engine_path = Path(value).expanduser().as_posix()
            save_config(self.cfg)
            self.notify(f"引擎路径已设置：{value}")
            self.run_worker(self._do_sync_schema(), group="schema", exclusive=True)

    def action_sync_schema(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        if not self.cfg.engine_path:
            self.notify("未设置引擎路径（按 p）", severity="error")
            return
        self.run_worker(self._do_sync_schema(), group="schema", exclusive=True)

    async def _do_sync_schema(self) -> None:
        try:
            # --help/--version 子进程最长 ~20s，放线程池避免冻 UI
            new = await asyncio.to_thread(sync_from_engine, self.cfg.engine_path)
        except RuntimeError as exc:
            self.notify(f"参数表同步失败：{exc}", severity="error", timeout=6)
            return
        old = schema_for(self.cfg)
        added, removed = diff_schemas(old, new)
        self.cfg.schema = new.to_dict()
        save_config(self.cfg)
        self.notify(
            f"参数表已更新：{len(new.params)} 个参数"
            + (f"（新增 {len(added)}，移除 {len(removed)}）" if added or removed else "")
        )

    def action_copy_logs(self) -> None:
        if not self.manager.logs:
            self.notify("暂无日志可复制", severity="warning")
            return
        self.copy_to_clipboard("\n".join(self.manager.logs))
        self.notify(
            f"已复制 {len(self.manager.logs)} 行日志到剪贴板（需终端支持 OSC 52；不支持时请用导出日志）"
        )

    def action_export_logs(self) -> None:
        if not self.manager.logs:
            self.notify("暂无日志可导出", severity="warning")
            return
        try:
            path = export_logs(list(self.manager.logs))
        except OSError as exc:
            self.notify(f"日志导出失败：{exc}", severity="error")
            return
        self.notify(f"日志已导出：{path}")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "copy-logs":
            self.action_copy_logs()
        elif event.button.id == "export-logs":
            self.action_export_logs()

    def action_search(self) -> None:
        self.push_screen(SearchScreen(self._filter), self._on_search)

    def _on_search(self, value) -> None:
        if value is None:
            return
        self._filter = value
        self._replay_logs()
        self.notify(f"日志过滤：{value!r}" if value else "已清除日志过滤")

    def action_quit_app(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        if self.manager.running:
            self.push_screen(QuitScreen(), self._on_quit_choice)
        else:
            self.exit()

    def _on_quit_choice(self, choice) -> None:
        if choice == "terminate":
            self.run_worker(self._terminate_and_exit(), exclusive=True, group="lifecycle")
        elif choice == "keep":
            self.exit()

    async def _terminate_and_exit(self) -> None:
        await self.manager.stop()
        self.exit()


def run_tui() -> None:
    LlamaMgrApp().run()
