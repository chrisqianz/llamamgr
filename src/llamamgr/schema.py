"""从 `llama-server --help` 派生的参数表（schema）。

设计：不再手工维护 flag 映射。首次内置一份随包 schema（由真实
`llama-server --help` 生成），之后可用 `llamamgr schema sync` 或 TUI 按 y
从当前引擎的 --help 重新生成并写回 config.json，新增/删除参数自动跟上。
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files

# boolval 的可选值：紧跟这些词时消费为值，否则视为裸开关
BOOLVAL_WORDS = {"on", "off", "auto", "true", "false", "yes", "no", "1", "0"}

_FLAG_TOKEN = r"-{1,2}[a-zA-Z][\w-]*"
_ROW_RE = re.compile(rf"^((?:{_FLAG_TOKEN}(?:,\s*)?)+)\s*(.*)$")
# 占位符形态：全大写词（N/FNAME/PATH/MODE/LEVEL...）、<...>、[on|off]、lo-hi、
# 逗号枚举（none,draft-simple,...）——描述词均为小写单词，可据此区分
_PLACEHOLDER_RE = re.compile(
    r"^(?:[A-Z][A-Z0-9_:\-]*(?:,\.\.\.|\.\.\.)?$|<[^>]*>|\[[^\]]+\]|lo-hi|[a-z][\w-]*,[a-z][\w-]*)"
)


@dataclass(frozen=True)
class ParamSpec:
    flag: str  # 本条目自身的 token，如 "-m" 或 "--model"
    long_name: str = ""  # 同行第一个长名（短 flag 的规范名来源，如 "--model"）
    kind: str = "bool"  # bool（裸开关）| value（必带值）| boolval（可选 on/off 值）
    placeholder: str = ""  # --help 中的占位符原文
    help: str = ""  # --help 描述首行

    @property
    def canonical(self) -> str:
        """options 字典键：长 token 用自身长名，短 token 用行内长名，否则短名。"""
        if self.flag.startswith("--"):
            return self.flag[2:].replace("-", "_")
        if self.long_name:
            return self.long_name[2:].replace("-", "_")
        return self.flag[1:]

    @property
    def display(self) -> str:
        return self.flag

    @property
    def render_flag(self) -> str:
        """build_argv 渲染用：有长名优先长名。"""
        return self.long_name or self.flag

    def to_dict(self) -> dict:
        return {
            "flag": self.flag,
            "long_name": self.long_name,
            "kind": self.kind,
            "placeholder": self.placeholder,
            "help": self.help,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ParamSpec:
        return cls(
            flag=str(data.get("flag") or ""),
            long_name=str(data.get("long_name") or ""),
            kind=str(data.get("kind") or "bool"),
            placeholder=str(data.get("placeholder") or ""),
            help=str(data.get("help") or ""),
        )


@dataclass
class Schema:
    params: list[ParamSpec] = field(default_factory=list)
    engine_version: str = ""
    source: str = ""  # 生成来源，如引擎路径

    def to_dict(self) -> dict:
        return {
            "engine_version": self.engine_version,
            "source": self.source,
            "params": [p.to_dict() for p in self.params],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Schema:
        return cls(
            params=[ParamSpec.from_dict(p) for p in data.get("params") or []],
            engine_version=str(data.get("engine_version") or ""),
            source=str(data.get("source") or ""),
        )

    def lookup(self, flag: str) -> ParamSpec | None:
        for spec in self.params:
            if flag == spec.flag:
                return spec
        return None

    def by_canonical(self, name: str) -> ParamSpec | None:
        for spec in self.params:
            if spec.canonical == name:
                return spec
        return None


def _placeholder_of(rest: str) -> tuple[str, str]:
    """从 flag 后剩余文本切出占位符，返回 (kind, placeholder)。"""
    if rest.startswith("[") and "]" in rest:
        return "boolval", rest[: rest.index("]") + 1]
    if rest.startswith("<"):
        # <...> 占位符可能跨词：<tensor name pattern>=<buffer type>,...
        m = re.match(r"^<.*?, ?\.\.\.", rest) or re.match(r"^<[^>]*>", rest)
        if m:
            return "value", m.group(0)
    elif rest and _PLACEHOLDER_RE.match(rest.split()[0]):
        return "value", rest.split()[0]
    return "bool", ""


def parse_help(text: str) -> list[ParamSpec]:
    """解析 llama-server --help：仅列首（0 缩进）行是 flag 行，续行缩进 40。

    每个 flag token 独立成条（--jinja 与 --no-jinja 分开），同行共享
    kind/占位符/描述。
    """
    specs: list[ParamSpec] = []
    for line in text.splitlines():
        if line[:1].isspace():
            continue  # 续行 / 空行
        m = _ROW_RE.match(line)
        if not m:
            continue
        rest = m.group(2).strip()
        kind, placeholder = _placeholder_of(rest)
        desc = rest[len(placeholder):].strip() if placeholder else rest
        toks = [t.strip() for t in m.group(1).split(",") if t.strip()]
        first_long = next((t for t in toks if t.startswith("--")), "")
        for tok in toks:
            # 长 token 用自身作长名（--ple/--shard 各自保留），短 token 用行内首个长名
            own_long = tok if tok.startswith('--') else first_long
            specs.append(
                ParamSpec(flag=tok, long_name=own_long, kind=kind, placeholder=placeholder, help=desc)
            )
    return specs


@lru_cache(maxsize=1)
def default_schema() -> Schema:
    """随包内置 schema（由真实 --help 生成，见 default_schema.json）。"""
    try:
        raw = (files("llamamgr") / "default_schema.json").read_text(encoding="utf-8")
        return Schema.from_dict(json.loads(raw))
    except (OSError, ValueError) as exc:
        raise RuntimeError("内置参数表缺失或损坏，请重新安装 llamamgr") from exc


def sync_from_engine(engine_path: str, timeout: float = 15.0) -> Schema:
    """运行 `<engine> --help`（失败时回退合并 stderr）生成新 schema。"""
    try:
        proc = subprocess.run(
            [engine_path, "--help"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"无法运行 {engine_path} --help：{exc}") from exc
    text = proc.stdout or proc.stderr
    params = parse_help(text)
    if not params:
        raise RuntimeError(f"{engine_path} --help 未解析到参数（退出码 {proc.returncode}）")
    version = ""
    try:
        v = subprocess.run(
            [engine_path, "--version"], capture_output=True, text=True, timeout=5, check=False
        )
        version = (v.stdout or v.stderr).strip().splitlines()[0] if (v.stdout or v.stderr) else ""
    except (OSError, subprocess.TimeoutExpired):
        pass
    return Schema(params=params, engine_version=version, source=engine_path)


def diff_schemas(old: Schema | None, new: Schema) -> tuple[list[str], list[str]]:
    """返回 (新增, 移除) 的规范名列表。"""
    old_names = {p.canonical for p in old.params} if old else set()
    new_names = {p.canonical for p in new.params}
    return sorted(new_names - old_names), sorted(old_names - new_names)


def schema_for(cfg) -> Schema:
    """优先用配置里同步过的 schema，否则内置默认。按 cfg.schema 身份缓存。"""
    raw = getattr(cfg, "schema", None)
    if raw:
        cached = getattr(cfg, "_schema_cache", None)
        if cached is not None and cached[0] is raw:
            return cached[1]
        try:
            schema = Schema.from_dict(raw)
        except (ValueError, TypeError, AttributeError):
            schema = default_schema()
        cfg._schema_cache = (raw, schema)  # type: ignore[attr-defined]
        return schema
    return default_schema()
