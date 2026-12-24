# llamamgr

`llama.cpp` 的 `llama-server` 终端管理 TUI（Textual 分栏界面）。完全解耦：不读取、不修改 `llama.cpp` 源码与编译流程。

## 安装

```bash
python3 -m venv .venv
.venv/bin/pip install -e .          # 或: pip install -r requirements.txt
```

依赖：`textual`、`psutil`（Python ≥ 3.10）。

## 使用

```bash
llamamgr                 # 进入 TUI
llamamgr run <模板名>    # 前台透传执行模板（Ctrl-C 退出）
```

### TUI 键位

| 键 | 功能 |
|---|---|
| `Enter` | 一键启动/切换（运行中时先确认） |
| `s` | 停止服务（SIGTERM，超时 SIGKILL） |
| `n` / `e` / `d` / `c` | 新建 / 编辑 / 删除 / 复制模板 |
| `p` | 引擎路径（`llama-server` 可执行文件，首次启动必填） |
| `/` | 日志关键词过滤（空提交清除） |
| `q` | 退出（运行中时询问：保持后台运行 / 同时终止进程） |

新建模板表单支持两种录入：逐项填写，或在「快捷导入」粘贴整条历史启动命令后按 `Tab` 自动拆解填充。未知参数原样透传，不丢失。

## 配置

`~/.config/llamamgr/config.json`（可用环境变量 `LLAMAMGR_CONFIG` 覆盖），每次增删改自动保存。

```json
{
  "engine_path": "/opt/llama.cpp/build/bin/llama-server",
  "templates": {
    "qwen": {"name": "qwen", "model": "/data/models/qwen.gguf", "ctx_size": 16384, "gpu_layers": 99, ...}
  }
}
```

## 结构

```
src/llamamgr/
  config.py   配置读写、模板模型、命令解析、argv 构建
  process.py  asyncio 子进程托管、日志环形缓冲（2000 行）、psutil 状态采样
  app.py      Textual 分栏界面与表单/弹窗
  cli.py      入口：无参数 TUI / run 前台模式
tests/        配置解析、进程托管、TUI pilot 测试
```

## 开发

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest tests/ -q
.venv/bin/ruff check src tests
```

## License

MIT + NO CLAUDE License (MITNC-1.0) —— 见 [LICENSE](LICENSE)。

除 Anthropic, PBC 及其关联方外，任何人均可自由使用、修改、分发与销售；
Anthropic 及其关联方（包括 Claude、Claude Code 等系统）不享有任何权利，
且禁止将本项目提供给上述方使用。
