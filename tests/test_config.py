import json

import pytest

from llamamgr.config import (
    Template,
    build_argv,
    load_config,
    parse_command,
    render_noncore,
    save_config,
    validate_engine_path,
)

GLIMMER = (
    "./llama.cpp/build-13/bin/llama-server -m ./models/Muse-Glimmer-1.5-30B-NVFP4.gguf "
    "--mmproj ./models/Muse-Glimmer-1.5-30B-mmproj.gguf "
    "-md ./models/Muse-Glimmer-1.5-30B-dflash.gguf --spec-type draft-dflash2 "
    "--spec-draft-n-max 7 --temp 1.0 --top-p 0.95 --top-k 64 "
    '--alias "Muse-Glimmer-1.5-30B" --host 0.0.0.0 --port 8001 -c 1048576 '
    "--fit off -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -ub 512 -b 2048"
)


def test_render_noncore_roundtrip():
    # 额外参数栏渲染 ↔ 拆解往返：alias/batch/ubatch/parallel/flash_attn/options/extra 不丢
    tpl = Template(
        name="t", model="/m/x.gguf", alias="X", batch_size=2048, ubatch_size=512,
        parallel=4, flash_attn=True,
        options={"ple": "/m/x-00002.gguf", "jinja": None, "temp": "1.0"},
        extra="--unknown-flag z",
    )
    text = render_noncore(None, tpl)
    back = parse_command("llama-server " + text)
    assert back.alias == "X" and back.batch_size == 2048 and back.ubatch_size == 512
    assert back.parallel == 4 and back.flash_attn is True
    assert back.options == tpl.options and back.extra == "--unknown-flag z"


def test_flash_attn_renders_with_explicit_value():
    # 裸 --flash-attn 会把下一个 flag 吃成值（llama.cpp 报错 unknown value）
    tpl = parse_command("llama-server -m /m/x.gguf -fa on --mmproj /m/mm.gguf")
    argv = build_argv("/bin/llama-server", tpl)
    assert argv[argv.index("--flash-attn") + 1] == "on"
    assert argv[argv.index("--mmproj") + 1] == "/m/mm.gguf"


def test_bare_boolval_renders_on():
    tpl = parse_command("llama-server -m /m/x.gguf --reasoning --temp 1.0")
    assert tpl.options["reasoning"] == "on"
    argv = build_argv("/bin/llama-server", tpl)
    assert argv[argv.index("--reasoning") + 1] == "on"
    assert argv[argv.index("--temp") + 1] == "1.0"


def test_bool_equals_false_skipped():
    tpl = parse_command("llama-server -m /m/x.gguf --jinja=false --fit off")
    assert "jinja" not in tpl.options
    assert tpl.options["fit"] == "off"


def test_value_missing_when_next_is_flag():
    with pytest.raises(ValueError, match="缺少值"):
        parse_command("llama-server -m -c 8192")


def test_parse_glimmer():
    tpl = parse_command(GLIMMER, name="glimmer")
    assert tpl.name == "glimmer"
    assert tpl.model.endswith("Muse-Glimmer-1.5-30B-NVFP4.gguf")
    assert tpl.ctx_size == 1048576
    assert tpl.gpu_layers == 999
    assert tpl.cache_type_k == "q8_0" and tpl.cache_type_v == "q8_0"
    assert tpl.host == "0.0.0.0" and tpl.port == 8001
    assert tpl.alias == "Muse-Glimmer-1.5-30B"
    assert tpl.flash_attn is True
    assert tpl.batch_size == 2048 and tpl.ubatch_size == 512
    assert tpl.options["spec_draft_model"] and tpl.options["spec_draft_model"].endswith("dflash.gguf")
    assert tpl.options["spec_type"] == "draft-dflash2"
    # --fit / -ngld（--spec-draft-ngl）已识别进 options；-fa on 已消费为 flash_attn=True
    assert tpl.options["fit"] == "off"
    assert tpl.options["spec_draft_ngl"] == "999"
    assert tpl.extra == ""


def test_build_argv_roundtrip():
    tpl = parse_command(GLIMMER, name="glimmer")
    argv = build_argv("/bin/llama-server", tpl)
    assert argv[0] == "/bin/llama-server"
    assert "-m" in argv and "-c" in argv and "--port" in argv
    assert "--flash-attn" in argv
    assert "--spec-draft-model" in argv  # options 下划线转连字符


def test_parse_simple_and_errors():
    tpl = parse_command("./llama-server -m x.gguf -c 8192 -ctk q8_0 --flash-attn")
    assert tpl.model == "x.gguf" and tpl.ctx_size == 8192
    assert tpl.cache_type_k == "q8_0" and tpl.flash_attn is True and tpl.extra == ""
    with pytest.raises(ValueError):
        parse_command("   ")
    with pytest.raises(ValueError):
        parse_command("./llama-server -m")  # 缺值
    with pytest.raises(ValueError):
        parse_command("./llama-server stray-positional")


def test_save_load_roundtrip(tmp_path):
    cfg_path = tmp_path / "config.json"
    from llamamgr.config import Config

    cfg = Config(engine_path="/opt/llama.cpp/build/bin/llama-server")
    cfg.templates["qwen"] = Template(name="qwen", model="/m/qwen.gguf", ctx_size=16384)
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.engine_path == cfg.engine_path
    assert loaded.templates["qwen"].model == "/m/qwen.gguf"
    assert json.loads(cfg_path.read_text())["templates"]["qwen"]["ctx_size"] == 16384


def test_parse_command_garbage_name_derives_alias():
    # 名称栏误粘整条命令时不采用，改从 --alias 派生（回归：曾把整条命令存为模板名）
    tpl = parse_command(GLIMMER, name=GLIMMER)
    assert tpl.name == "Muse-Glimmer-1.5-30B"
    assert tpl.model.endswith("NVFP4.gguf")


def test_parse_command_no_name_derives_from_model():
    tpl = parse_command("llama-server -m /m/my-model-Q8_0.gguf -c 8192")
    assert tpl.name == "my-model-Q8_0"


def test_load_config_heals_bad_key(tmp_path):
    # 旧版脏配置：键是整条命令。加载时按 alias 修复并同步 tpl.name
    path = tmp_path / "config.json"
    tpl = Template(name=GLIMMER, model="/m/x.gguf", alias="healed-name")
    path.write_text(json.dumps({"engine_path": "", "templates": {GLIMMER: tpl.to_dict()}}))
    cfg = load_config(path)
    assert list(cfg.templates) == ["healed-name"]
    assert cfg.templates["healed-name"].name == "healed-name"


def test_validate_engine_path(tmp_path):
    assert validate_engine_path("") is not None
    assert validate_engine_path("/no/such/llama-server") is not None
    exe = tmp_path / "llama-server"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    assert validate_engine_path(str(exe)) is None


def test_parse_attached_short_and_fit():
    t = parse_command("llama-server -m /m/x.gguf -c1048576 --fit off -t 8 --gpu-layers 33")
    assert t.ctx_size == 1048576
    assert t.gpu_layers == 33
    assert t.options["fit"] == "off"
    assert t.options["threads"] == "8"
    argv = build_argv("/ENG", t)
    assert "--fit" in argv and argv[argv.index("--fit") + 1] == "off"


def test_export_logs_writes_atomically(tmp_path):
    from llamamgr.config import export_logs

    target = tmp_path / "nested" / "out.log"
    result = export_logs(["a", "b"], target)
    assert result == target
    assert target.read_text(encoding="utf-8") == "a\nb\n"
    assert not list(tmp_path.rglob("*.tmp"))


def test_expand_only_whole_substitution(tmp_path):
    from llamamgr.config import _expand_shell_value, parse_command

    assert _expand_shell_value("$(printf 16)") == "16"
    assert _expand_shell_value("`printf 8`") == "8"
    # 内嵌替换与紧贴元字符一律保留原文、不执行
    marker = tmp_path / "pwned"
    assert _expand_shell_value(f"x$(touch {marker})y") == f"x$(touch {marker})y"
    assert _expand_shell_value(f"$(printf 4)&&touch{chr(36)}{{IFS}}{marker}") == (
        f"$(printf 4)&&touch{chr(36)}{{IFS}}{marker}"
    )
    assert not marker.exists()
    tpl = parse_command(f"llama-server -m /m/x.gguf --alias a$(touch {marker})b")
    assert tpl.alias == f"a$(touch {marker})b"
    assert not marker.exists()


def test_load_config_malformed_shapes_do_not_crash(tmp_path):
    from llamamgr.config import load_config

    p = tmp_path / "config.json"
    p.write_text('["not", "a", "dict"]', encoding="utf-8")
    assert load_config(p).templates == {}
    p.write_text('{"templates": ["x"], "engine_path": 42}', encoding="utf-8")
    cfg = load_config(p)
    assert cfg.templates == {} and cfg.engine_path == "42"
    p.write_text(
        '{"templates": {"t": {"name": "t", "ctx_size": "8192", "flash_attn": "false", '
        '"options": "nope", "port": "bad"}}}',
        encoding="utf-8",
    )
    tpl = load_config(p).templates["t"]
    assert tpl.ctx_size == 8192 and tpl.flash_attn is False
    assert tpl.options == {} and tpl.port == 0


def test_load_config_corrupt_json_is_backed_up(tmp_path):
    from llamamgr.config import load_config

    p = tmp_path / "config.json"
    p.write_text("{not json", encoding="utf-8")
    assert load_config(p).templates == {}
    assert (tmp_path / "config.json.bak").read_text(encoding="utf-8") == "{not json"
    assert not p.exists()


def test_parse_attached_multi_char_short_flags():
    tpl = parse_command("llama-server -m /m/x.gguf -ngl999 -ngld33 -ub512 -c8192")
    assert tpl.gpu_layers == 999
    assert tpl.options["spec_draft_ngl"] == "33"
    assert tpl.ubatch_size == 512
    assert tpl.ctx_size == 8192
    assert tpl.extra == ""


def test_parse_taskset_prefix():
    tpl = parse_command("taskset 0x1 ./llama-server -m /m/x.gguf -c 4096")
    assert tpl.model == "/m/x.gguf" and tpl.ctx_size == 4096
    tpl = parse_command("taskset -c 0-1 ./llama-server -m /m/x.gguf")
    assert tpl.model == "/m/x.gguf"


def test_export_logs_unique_names(tmp_path, monkeypatch):
    from llamamgr.config import export_logs

    monkeypatch.setenv("LLAMAMGR_LOG_DIR", str(tmp_path))
    first, second = export_logs(["a"]), export_logs(["b"])
    assert first != second
    assert first.read_text(encoding="utf-8") == "a\n"
    assert second.read_text(encoding="utf-8") == "b\n"
