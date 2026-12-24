"""参数表（schema）：--help 解析、命令替换展开、引擎同步。"""

import stat

import pytest

from llamamgr.config import build_argv, parse_command
from llamamgr.schema import diff_schemas, parse_help, sync_from_engine

HELP_FIXTURE = """----- common params -----
-h,    --help, --usage                  print usage and exit
--version                               show version and build info
-fa,   --flash-attn [on|off|auto]       set Flash Attention use
-t,    --threads N                      number of CPU threads
-m,    --model FNAME                    model path to load
-ot,   --override-tensor <tensor name pattern>=<buffer type>,...
                                        tensor override (continuation line)
--jinja, --no-jinja                     whether to use jinja template engine
--reasoning [on|off|auto]               Use reasoning/thinking in the chat
--reasoning-effort LEVEL                reasoning effort level
--reasoning-preserve, --no-reasoning-preserve
                                        preserve reasoning
--spec-type none,draft-simple,draft-mtp use speculative decoding preset
--spec-draft-model, -md, --model-draft FNAME
                                        draft model
--lazy-mode MODE                        on-demand reading of certain tensors
"""


def test_parse_help_kinds_and_flags():
    specs = parse_help(HELP_FIXTURE)
    by_flag = {s.flag: s for s in specs}
    assert by_flag["-t"].kind == "value" and by_flag["-t"].canonical == "threads"
    assert by_flag["--threads"].canonical == "threads"
    assert by_flag["-fa"].kind == "boolval" and by_flag["-fa"].placeholder == "[on|off|auto]"
    assert by_flag["--jinja"].kind == "bool" and by_flag["--no-jinja"].kind == "bool"
    assert by_flag["--no-reasoning-preserve"].canonical == "no_reasoning_preserve"
    assert by_flag["-ot"].kind == "value"
    assert by_flag["-ot"].placeholder == "<tensor name pattern>=<buffer type>,..."
    assert by_flag["--spec-type"].kind == "value"
    assert by_flag["-md"].canonical == "spec_draft_model"
    assert by_flag["--model-draft"].canonical == "model_draft"
    assert by_flag["--reasoning-effort"].placeholder == "LEVEL"
    assert len(specs) == 23  # 每 flag token 一条；续行不计


def test_parse_help_ignores_continuation_and_headers():
    specs = parse_help("----- x -----\n    --not-a-flag N\n-h, --help  print usage\n")
    assert [s.flag for s in specs] == ["-h", "--help"]


def test_parse_user_example():
    cmd = (
        'llama-server --jinja --reasoning on --reasoning-effort 75 --no-reasoning-preserve '
        '--load-mode mmap --lazy-mode on -ngl 99 '
        '-ot "per_layer_token_embd\\.weight=CPU,blk\\.([8-9]|[1-3][0-9])\\.ffn_.*_exps\\.=CPU" '
        '-fa on -ctk q8_0 -ctv q8_0 -c 131072 -b 4096 -ub 1024 -np 1 '
        "-t $(printf 16) --alias qwen"
    )
    tpl = parse_command(cmd, name="qwen")
    assert tpl.options["jinja"] is None
    assert tpl.options["reasoning"] == "on"
    assert tpl.options["reasoning_effort"] == "75"
    assert tpl.options["no_reasoning_preserve"] is None
    assert tpl.options["load_mode"] == "mmap"
    assert tpl.options["lazy_mode"] == "on"
    assert tpl.options["override_tensor"] and tpl.options["override_tensor"].endswith("_exps\\.=CPU")
    assert tpl.flash_attn is True
    assert tpl.ctx_size == 131072 and tpl.batch_size == 4096 and tpl.ubatch_size == 1024
    assert tpl.parallel == 1 and tpl.gpu_layers == 99
    assert tpl.options["threads"] == "16"  # $(...) 已展开
    argv = build_argv("/ENG", tpl)
    assert "--override-tensor" in argv  # 渲染用长名
    assert "--jinja" in argv and argv.index("--jinja") + 1 < len(argv)
    assert "--threads" in argv and argv[argv.index("--threads") + 1] == "16"


def test_parse_awk_substitution_kept_when_unexpandable():
    # 命令不存在：展开失败保留原文，导入不崩
    tpl = parse_command("llama-server -m /m/x.gguf -t $(nonexistent_cmd_xyz_123 --all | awk '{print int($1/2)}')")
    assert tpl.options["threads"] and tpl.options["threads"].startswith("$")


def test_sync_from_engine_fake(tmp_path):
    engine = tmp_path / "fake-llama-server"
    engine.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--help" ]; then cat <<\'EOF\'\n'
        "-t, --threads N  threads\n"
        "--jinja, --no-jinja  jinja\n"
        "EOF\n"
        'elif [ "$1" = "--version" ]; then echo "fake 1.2.3"; fi\n'
    )
    engine.chmod(engine.stat().st_mode | stat.S_IXUSR)
    schema = sync_from_engine(str(engine))
    assert {s.canonical for s in schema.params} == {"threads", "jinja", "no_jinja"}
    assert schema.engine_version == "fake 1.2.3"
    assert schema.source == str(engine)


def test_parse_comma_placeholder_flags():
    # FNAME,... 这类逗号列表占位符是 value 而非 bool（--ple/--shard/--lora-scaled）
    specs = parse_help(
        "--ple, --shard FNAME,...                extra GGUF shards for the model\n"
        "--lora-scaled FNAME:SCALE,...           path to LoRA adapter\n"
    )
    by_flag = {s.flag: s for s in specs}
    assert by_flag["--ple"].kind == "value" and by_flag["--ple"].placeholder == "FNAME,..."
    assert by_flag["--shard"].kind == "value" and by_flag["--shard"].long_name == "--shard"
    assert by_flag["--lora-scaled"].kind == "value"

    tpl = parse_command("llama-server -m /m/x.gguf --ple /m/x-00002-of-00004.gguf")
    assert tpl.options["ple"] == "/m/x-00002-of-00004.gguf"
    assert "--ple" in build_argv("/bin/llama-server", tpl)


def test_sync_from_engine_missing(tmp_path):
    with pytest.raises(RuntimeError, match="无法运行"):
        sync_from_engine(str(tmp_path / "nope"))


def test_diff_schemas():
    from llamamgr.schema import ParamSpec, Schema

    a = Schema(params=[ParamSpec(flag="-t", long_name="--threads", kind="value")])
    b = Schema(
        params=[
            ParamSpec(flag="-t", long_name="--threads", kind="value"),
            ParamSpec(flag="--jinja", kind="bool"),
        ]
    )
    added, removed = diff_schemas(a, b)
    assert added == ["jinja"] and removed == []
    added, removed = diff_schemas(b, a)
    assert added == [] and removed == ["jinja"]
