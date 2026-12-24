"""配置与模板存储（~/.config/llamamgr/config.json），命令解析与 argv 构建。

解耦原则：不读取 llama.cpp 源码，只认用户给的 llama-server 路径与启动参数。
所有写回原子写（tmp + os.replace）。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .schema import BOOLVAL_WORDS, Schema, default_schema

DEFAULT_CONFIG_DIR = Path.home() / ".config" / "llamamgr"


def config_path() -> Path:
    """每次读 env，便于测试覆盖。"""
    return Path(os.environ.get("LLAMAMGR_CONFIG", DEFAULT_CONFIG_DIR / "config.json"))


DEFAULT_LOG_DIR = Path.home() / ".local" / "state" / "llamamgr" / "logs"


def log_export_dir() -> Path:
    """日志导出目录；每次读 env，便于测试覆盖。"""
    return Path(os.environ.get("LLAMAMGR_LOG_DIR", DEFAULT_LOG_DIR))


def export_logs(lines: list[str] | tuple[str, ...], path: Path | None = None) -> Path:
    """把日志行原子写到文件（tmp + os.replace），返回实际路径。"""
    stamp = time.strftime('%Y%m%d-%H%M%S') + f"-{time.time_ns() // 1000:06d}"
    p = path or log_export_dir() / f"llamamgr-{stamp}.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".log.tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, p)
    return p


@dataclass
class Template:
    name: str
    model: str = ""
    ctx_size: int = 0
    gpu_layers: int = 0
    cache_type_k: str = ""
    cache_type_v: str = ""
    host: str = ""
    port: int = 0
    alias: str = ""
    batch_size: int = 0
    ubatch_size: int = 0
    parallel: int = 0
    flash_attn: bool = False
    extra: str = ""  # 额外参数原文（shlex 拆解后透传）
    options: dict[str, str | None] = field(default_factory=dict)  # schema 已知 flag → 值（规范名）；None=裸开关

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Template:
        if not isinstance(data, dict):
            data = {}
        int_fields = {
            f.name for f in cls.__dataclass_fields__.values() if f.type in (int, "int")
        }
        kwargs: dict = {}
        for k, v in data.items():
            if k not in cls.__dataclass_fields__:
                continue
            if k in int_fields:
                try:
                    kwargs[k] = int(v)
                except (TypeError, ValueError):
                    kwargs[k] = 0
            elif k == "flash_attn":
                kwargs[k] = v if isinstance(v, bool) else str(v).lower() in ("true", "1", "on", "yes")
            elif k == "options":
                kwargs[k] = {
                    str(ok): (None if ov is None else str(ov)) for ok, ov in v.items()
                } if isinstance(v, dict) else {}
            elif k == "name":
                kwargs[k] = str(v)
            else:
                kwargs[k] = str(v or "")
        return cls(**kwargs)


class Config:
    def __init__(
        self,
        engine_path: str = "",
        templates: dict[str, Template] | None = None,
        schema: dict | None = None,
        theme: str = "textual-dark",
    ):
        self.engine_path = engine_path
        self.templates: dict[str, Template] = templates or {}
        self.schema: dict | None = schema  # 从引擎 --help 同步的参数表（dict 形态）
        self.theme = theme  # ^p 命令面板切换的主题，持久化

    def to_dict(self) -> dict:
        data: dict = {
            "engine_path": self.engine_path,
            "templates": {k: v.to_dict() for k, v in self.templates.items()},
            "theme": self.theme,
        }
        if self.schema is not None:
            data["schema"] = self.schema
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Config:
        if not isinstance(data, dict):
            return cls()
        templates: dict[str, Template] = {}
        raw_templates = data.get("templates")
        if not isinstance(raw_templates, dict):
            raw_templates = {}
        for k, v in raw_templates.items():
            if not isinstance(v, dict):
                continue
            tpl = Template.from_dict(v)
            # 修复历史脏数据：键是整条命令等非法名时按 alias/模型派生重命名
            key = k if _is_valid_name(k) else _derive_name(k, tpl)
            while key in templates:
                key = f"{key}-2"
            tpl.name = key
            templates[key] = tpl
        schema = data.get("schema") if isinstance(data.get("schema"), dict) else None
        return cls(
            engine_path=str(data.get("engine_path") or ""),
            templates=templates,
            schema=schema,
            theme=str(data.get("theme") or "textual-dark"),
        )


def load_config(path: Path | None = None) -> Config:
    p = path or config_path()
    if not p.is_file():
        return Config()
    try:
        return Config.from_dict(json.loads(p.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError, AttributeError):
        # 损坏时先备份再返回空配置，避免下次保存直接覆盖丢失数据
        try:
            os.replace(p, p.with_suffix(".json.bak"))
        except OSError:
            pass
        return Config()


def save_config(cfg: Config, path: Path | None = None) -> None:
    p = path or config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    os.chmod(tmp, 0o600)  # 模板 options 可能含 --api-key 等敏感值
    os.replace(tmp, p)


def validate_engine_path(path: str) -> str | None:
    """返回错误信息；路径存在且可执行时返回 None。"""
    if not path:
        return "未设置引擎路径（按 p 设置）"
    p = Path(path).expanduser()
    if not p.is_file():
        return f"引擎路径不存在：{path}"
    if not os.access(p, os.X_OK):
        return f"引擎路径不可执行：{path}"
    return None


# ---------------------------------------------------------------- 命令解析
# 核心字段：schema 规范名 → 模板属性 + 类型。非核心的 schema 已知 flag
# 一律进 options（规范名 → 原始值），未知 flag 进 extra 透传。
_CORE_BY_CANONICAL: dict[str, tuple[str, str]] = {
    "model": ("model", "str"),
    "ctx_size": ("ctx_size", "int"),
    "gpu_layers": ("gpu_layers", "int"),
    "cache_type_k": ("cache_type_k", "str"),
    "cache_type_v": ("cache_type_v", "str"),
    "host": ("host", "str"),
    "port": ("port", "int"),
    "alias": ("alias", "str"),
    "batch_size": ("batch_size", "int"),
    "ubatch_size": ("ubatch_size", "int"),
    "parallel": ("parallel", "int"),
    "flash_attn": ("flash_attn", "bool"),
}

_SKIP_CANONICAL = {"help", "usage", "version"}

def _strip_prefix(tokens: list[str]) -> list[str]:
    """去掉 sudo/env/setsid/nohup/taskset 与 VAR=val 前缀，及首个二进制 token。"""
    while tokens:
        if tokens[0] == "taskset":
            tokens = tokens[1:]
            while tokens and tokens[0].startswith("-"):
                # -c / -p / --cpu-list 等带参选项：连同其参数一起跳过
                if tokens[0] in ("-c", "-p", "--cpu-list", "--cpuset") and len(tokens) > 1:
                    tokens = tokens[2:]
                else:
                    tokens = tokens[1:]
            if tokens:
                tokens = tokens[1:]  # 掩码（0x1）或 CPU 列表（0-1）
            continue
        if tokens[0] in ("sudo", "env", "setsid", "nohup") or "=" in tokens[0]:
            tokens = tokens[1:]
            continue
        break
    if tokens and ("/" in tokens[0] or tokens[0].startswith("llama")):
        tokens = tokens[1:]
    return tokens


def _is_valid_name(name: str) -> bool:
    return bool(name) and not any(c.isspace() or c in "/\\" for c in name)


def _sanitize_name(raw: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "._-" else "-" for c in raw.strip())
    return cleaned.strip("-._") or "template"


def _derive_name(raw: str, tpl: Template) -> str:
    """从 alias / 模型文件名派生合法模板名（raw 仅在合法时采用）。"""
    if _is_valid_name(raw):
        return raw
    if tpl.alias:
        return _sanitize_name(tpl.alias)
    if tpl.model:
        return _sanitize_name(Path(tpl.model).stem)
    return "template"


def _single_substitution(value: str) -> str | None:
    """值整体恰好是单个 $(...) 或单个反引号替换时返回内层命令，否则 None。

    防止把未加引号的原始值拼进 sh -c：值中出现 $(...) 之外的 shell
    元字符（; | & > < 等紧贴拼接）时一律不执行，保留原文。
    """
    if value.startswith("$("):
        depth = 0
        for i, c in enumerate(value):
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    return value[2:i] if i == len(value) - 1 else None
        return None
    if len(value) >= 2 and value.startswith("`") and value.endswith("`"):
        inner = value[1:-1]
        return inner if inner and "`" not in inner else None
    return None


def _expand_shell_value(value: str) -> str:
    """展开 $(...) / 反引号命令替换（导入时执行一次，失败保留原文）。

    如 -t $(nproc --all | awk '{print int($1/2)}') → 实际线程数。
    仅当值整体恰好是单个替换时才执行内层命令；内嵌替换一律保留原文。
    """
    inner = _single_substitution(value)
    if inner is None:
        return value
    try:
        proc = subprocess.run(
            ["sh", "-c", inner], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return value
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else value


def _take_value(
    tokens: list[str], i: int, flag: str, inline_val: str, sep: str, schema: Schema | None = None
) -> tuple[str, int]:
    """取 flag 的值：= 内联优先，否则取下一个 token。返回 (值, 下一个下标)。"""
    if sep:
        return inline_val, i + 1
    if i + 1 >= len(tokens):
        raise ValueError(f"{flag} 缺少值")
    nxt = tokens[i + 1]
    # 下一个 token 是已知 flag 时视为缺值，避免把 -c 吞成 --model 的值
    if schema is not None and schema.lookup(nxt) is not None and not re.match(r"^-\d", nxt):
        raise ValueError(f"{flag} 缺少值")
    return nxt, i + 2


def _split_command(text: str) -> list[str]:
    """拆分启动命令：引号与 $(...) / 反引号命令替换按整体切分（shlex 做不到）。"""
    tokens: list[str] = []
    cur: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            if cur:
                tokens.append("".join(cur))
                cur = []
            i += 1
        elif c in "'\"":
            i += 1
            while i < n and text[i] != c:
                # 双引号内反斜杠仅转义 $ ` " \ 换行，其余原样（如 \.）
                if c == '"' and text[i] == "\\" and i + 1 < n and text[i + 1] in '$`"\\\n':
                    cur.append(text[i + 1])
                    i += 2
                else:
                    cur.append(text[i])
                    i += 1
            i += 1  # 跳过闭引号
        elif text.startswith("$(", i):
            depth, start = 0, i
            while i < n:
                if text[i] == "(":
                    depth += 1
                elif text[i] == ")":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            cur.append(text[start:i])
        elif c == "`":
            j = text.find("`", i + 1)
            j = n if j == -1 else j + 1
            cur.append(text[i:j])
            i = j
        elif c == "\\" and i + 1 < n:
            cur.append(text[i + 1])
            i += 2
        else:
            cur.append(c)
            i += 1
    if cur:
        tokens.append("".join(cur))
    return tokens


def parse_command(text: str, name: str = "", schema: Schema | None = None) -> Template:
    """按参数表（默认内置 schema）拆解启动命令；未知 flag 原样进 extra 透传。"""
    if schema is None:
        schema = default_schema()
    tokens = _split_command(text.strip())
    if not tokens:
        raise ValueError("命令为空")
    tokens = _strip_prefix(tokens)
    tpl = Template(name="")
    extra_tokens: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        flag, sep, inline_val = tok.partition("=")
        spec = schema.lookup(flag)
        if spec is None and len(flag) > 2 and flag.startswith("-") and not flag.startswith("--"):
            # 短参数连写：-c1048576 / -ngl999 → 最长 value 型短 flag 前缀 + 余下作值
            for cut in range(len(flag) - 1, 1, -1):
                attached = schema.lookup(flag[:cut])
                if attached is not None and attached.kind == "value":
                    flag, sep, inline_val = flag[:cut], "=", flag[cut:]
                    spec = attached
                    break
        if spec is None:
            if not flag.startswith("-"):
                raise ValueError(f"无法识别的位置参数：{tok}")
            # 未知 flag：成对透传（带 = 的单 token 直接透传）
            extra_tokens.append(tok)
            if not sep and i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                extra_tokens.append(tokens[i + 1])
                i += 2
            else:
                i += 1
            continue
        if spec.canonical in _SKIP_CANONICAL:
            i += 1
            continue
        core = _CORE_BY_CANONICAL.get(spec.canonical)
        if spec.kind in ("bool", "boolval"):
            if sep:
                val = inline_val.lower()
                if spec.kind == "bool":
                    if val in ("off", "false", "no", "0"):
                        i += 1
                        continue  # --flag=false 等价于未设
                    word = None
                else:
                    word = val if val in BOOLVAL_WORDS else inline_val
                i += 1
            elif spec.kind == "boolval" and i + 1 < len(tokens) and tokens[i + 1].lower() in BOOLVAL_WORDS:
                word = tokens[i + 1].lower()
                i += 2
            else:
                word = None
                i += 1
            if core is not None:
                setattr(tpl, core[0], word is None or word in ("on", "auto", "true", "yes", "1"))
            else:
                if spec.kind == "boolval" and word is None:
                    word = "on"  # 裸 --flash-attn/--reasoning 等价于 on，渲染时不裸发
                tpl.options[spec.canonical] = word
            continue
        value, i = _take_value(tokens, i, flag, inline_val, sep, schema)
        value = _expand_shell_value(value)
        if core is not None:
            if core[1] == "int":
                try:
                    value = int(value)
                except ValueError as exc:
                    raise ValueError(f"{flag} 的值不是整数：{value!r}") from exc
            setattr(tpl, core[0], value)
        else:
            tpl.options[spec.canonical] = value
    tpl.extra = " ".join(extra_tokens)
    tpl.name = _derive_name(name, tpl)  # 名称栏粘进整条命令时不采用，改派生
    return tpl


def render_noncore(schema: Schema | None, tpl: Template) -> str:
    """把非表单字段（alias/batch/ubatch/parallel/flash_attn/options/extra）渲染成可编辑文本。

    表单「额外参数」栏的唯一数据源：导入/编辑时显示，保存时再 parse_command 回填。
    """
    if schema is None:
        schema = default_schema()
    parts: list[str] = []
    if tpl.alias:
        parts += ["--alias", tpl.alias]
    if tpl.batch_size:
        parts += ["-b", str(tpl.batch_size)]
    if tpl.ubatch_size:
        parts += ["-ub", str(tpl.ubatch_size)]
    if tpl.parallel:
        parts += ["--parallel", str(tpl.parallel)]
    if tpl.flash_attn:
        parts += ["--flash-attn", "on"]
    for key, value in tpl.options.items():
        spec = schema.by_canonical(key)
        if spec and spec.kind == "value" and not value:
            continue  # 值类参数无值时裸发会吃掉下一个 flag
        flag = spec.render_flag if spec else f"--{key.replace('_', '-')}"
        parts.append(flag)
        if spec and spec.kind == "boolval" and not value:
            value = "on"
        if value:
            parts.append(value)
    if tpl.extra:
        parts.append(tpl.extra)
    return " ".join(parts)


def build_argv(engine_path: str, tpl: Template, schema: Schema | None = None) -> list[str]:
    """模板 → llama-server argv（核心字段固定顺序，其余 options 与 extra 透传）。"""
    if schema is None:
        schema = default_schema()
    argv = [Path(engine_path).expanduser().as_posix()]
    if tpl.model:
        argv += ["-m", Path(tpl.model).expanduser().as_posix()]
    if tpl.ctx_size:
        argv += ["-c", str(tpl.ctx_size)]
    if tpl.gpu_layers:
        argv += ["-ngl", str(tpl.gpu_layers)]
    if tpl.cache_type_k:
        argv += ["-ctk", tpl.cache_type_k]
    if tpl.cache_type_v:
        argv += ["-ctv", tpl.cache_type_v]
    if tpl.host:
        argv += ["--host", tpl.host]
    if tpl.port:
        argv += ["--port", str(tpl.port)]
    if tpl.alias:
        argv += ["--alias", tpl.alias]
    if tpl.batch_size:
        argv += ["-b", str(tpl.batch_size)]
    if tpl.ubatch_size:
        argv += ["-ub", str(tpl.ubatch_size)]
    if tpl.parallel:
        argv += ["--parallel", str(tpl.parallel)]
    if tpl.flash_attn:
        argv += ["--flash-attn", "on"]
    for key, value in tpl.options.items():
        spec = schema.by_canonical(key)
        if spec and spec.kind == "value" and not value:
            continue  # 值类参数无值时裸发会吃掉下一个 flag
        flag = spec.render_flag if spec else f"--{key.replace('_', '-')}"
        if spec and spec.kind == "boolval" and not value:
            value = "on"
        argv.append(flag)
        if value:  # None / "" 为裸开关（仅 bool 类）
            argv.append(value)
    if tpl.extra:
        argv += _split_command(tpl.extra)
    return argv
