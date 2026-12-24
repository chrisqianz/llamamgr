"""CLI 入口：无参数进入 TUI；`llamamgr run <模板>` 前台透传执行模板。

另有 `llamamgr schema sync|list`：从当前引擎的 --help 同步/查看参数表。
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from .config import build_argv, load_config, save_config, validate_engine_path
from .schema import diff_schemas, schema_for, sync_from_engine

SENSITIVE_FLAGS = {"--api-key", "--hf-token"}


def _mask_argv(argv: list[str]) -> list[str]:
    """打印 argv 时打码敏感 flag 的值（--api-key / --hf-token），避免密钥进终端滚动与日志。"""
    masked: list[str] = []
    hide_next = False
    for tok in argv:
        if hide_next:
            masked.append("***")
            hide_next = False
            continue
        flag, sep, _ = tok.partition("=")
        if flag in SENSITIVE_FLAGS:
            masked.append(f"{flag}=***" if sep else flag)
            hide_next = not sep
            continue
        masked.append(tok)
    return masked


def _run_foreground(name: str) -> int:
    cfg = load_config()
    tpl = cfg.templates.get(name)
    if tpl is None:
        print(f"模板不存在：{name}（可用：{', '.join(sorted(cfg.templates)) or '无'}）", file=sys.stderr)
        return 2
    err = validate_engine_path(cfg.engine_path)
    if err:
        print(err, file=sys.stderr)
        return 2
    argv = build_argv(cfg.engine_path, tpl, schema_for(cfg))
    print(f"启动 {name}：{' '.join(_mask_argv(argv))}", file=sys.stderr)
    try:
        return subprocess.run(argv, check=False).returncode
    except KeyboardInterrupt:
        return 130


def _schema_sync(engine: str = "") -> int:
    cfg = load_config()
    engine_path = engine or cfg.engine_path
    err = validate_engine_path(engine_path)
    if err:
        print(err, file=sys.stderr)
        return 2
    try:
        new = sync_from_engine(engine_path)
    except RuntimeError as exc:
        print(f"参数表同步失败：{exc}", file=sys.stderr)
        return 2
    old = schema_for(cfg)
    added, removed = diff_schemas(old, new)
    cfg.schema = new.to_dict()
    save_config(cfg)
    print(f"参数表已更新：{len(new.params)} 个参数（来源 {engine_path}）")
    if added:
        print(f"新增：{', '.join(added)}")
    if removed:
        print(f"移除：{', '.join(removed)}")
    return 0


def _schema_list() -> int:
    schema = schema_for(load_config())
    for spec in schema.params:
        desc = spec.help
        if len(desc) > 60:
            desc = desc[:57] + "…"
        print(f"{spec.display:<42} {spec.kind:<7} {spec.placeholder:<28} {desc}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llamamgr", description="llama.cpp llama-server 管理 TUI")
    sub = parser.add_subparsers(dest="command")
    run_p = sub.add_parser("run", help="前台执行指定模板（透传 llama-server）")
    run_p.add_argument("name", help="模板名")
    schema_p = sub.add_parser("schema", help="参数表（来自 llama-server --help）")
    schema_sub = schema_p.add_subparsers(dest="schema_command")
    sync_p = schema_sub.add_parser("sync", help="从引擎 --help 重新生成参数表")
    sync_p.add_argument("--engine", default="", help="引擎路径（默认用配置中的）")
    schema_sub.add_parser("list", help="列出当前参数表")
    args = parser.parse_args(argv)
    if args.command == "run":
        return _run_foreground(args.name)
    if args.command == "schema":
        if args.schema_command == "sync":
            return _schema_sync(args.engine)
        if args.schema_command == "list":
            return _schema_list()
        schema_p.print_help()
        return 2
    from .app import run_tui

    run_tui()
    return 0


if __name__ == "__main__":
    sys.exit(main())
