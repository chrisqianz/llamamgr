from llamamgr.cli import _mask_argv


def test_mask_argv_separate_and_equals_forms():
    assert _mask_argv(["llama-server", "--api-key", "secret123", "--hf-token=tok"]) == [
        "llama-server",
        "--api-key",
        "***",
        "--hf-token=***",
    ]


def test_mask_argv_leaves_other_flags():
    assert _mask_argv(["llama-server", "-m", "/m/x.gguf", "--api-key-file", "/run/k"]) == [
        "llama-server",
        "-m",
        "/m/x.gguf",
        "--api-key-file",
        "/run/k",
    ]
