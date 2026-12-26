"""One model folder for a model's variants (1.24): models/<model>/gguf/,
checkpoint/, cv/ ... all join the group <model>, for every model type."""
from __future__ import annotations

import json
import os

import pytest
from click.testing import CliRunner

from llm_runner import backends, cli, registry
from llm_runner import process as proc

from test_apply import host  # noqa: F401  (fixture)
from test_cv import _cv_folder
from test_labels import _gguf
from test_omni import _flux


def _checkpoint(d, decider=False):
    d.mkdir(parents=True)
    (d / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}')
    (d / "model.safetensors").write_bytes(b"")
    if decider:
        (d / "decider_config.json").write_text("{}")
    return d


@pytest.fixture
def folders(host):  # noqa: F811
    m = registry.MODELS_DIR
    _gguf(m / "inkling" / "gguf" / "Inkling-Q4_K_XL.gguf")
    _gguf(m / "inkling" / "gguf" / "mmproj-F16.gguf")
    _gguf(m / "inkling" / "gguf" / "dspark-Inkling-Q8_0.gguf")
    _checkpoint(m / "inkling" / "checkpoint")
    _checkpoint(m / "decider-2b" / "checkpoint", decider=True)
    _flux(m, "flux-dev/checkpoint", dit=1024, t5=1024)
    _cv_folder(m / "detector", "cv")
    _gguf(m / "gemma" / "Gemma-Q4.gguf")            # the old layout: files in the folder
    _gguf(m / "loose-Q8_0.gguf")                    # right in MODELS_DIR
    return host


def _specs():
    return registry.discover_models(registry.MODELS_DIR)


def test_every_type_gets_its_key_backend_and_the_folder_as_group(folders):
    specs = _specs()
    expect = {"inkling-q4_k_xl": (backends.LLAMA, "inkling"),
              "inkling-checkpoint": (backends.VLLM, "inkling"),
              "decider-2b-checkpoint": (backends.DECIDER, "decider-2b"),
              "flux-dev-checkpoint": (backends.OMNI, "flux-dev"),
              "detector-cv": (backends.ONNX, "detector"),
              "gemma-q4": (backends.LLAMA, "gemma"),
              "loose-q8_0": (backends.LLAMA, ""),
              "qwen3-v1": (backends.VLLM, "")}
    for key, (backend, group) in expect.items():
        assert key in specs, (key, sorted(specs))
        assert specs[key].backend == backend, key
        assert registry.default_group(specs[key].model_path) == group, key
    ink = specs["inkling-q4_k_xl"]
    assert ink.mmproj_path.name == "mmproj-F16.gguf" and ink.draft_path.name.startswith("dspark")
    # Each format's size is its own subfolder's.
    assert specs["inkling-checkpoint"].size == backends.hf_dir_size(
        registry.MODELS_DIR / "inkling" / "checkpoint")


def test_both_formats_start_in_the_folders_group(folders):
    r = CliRunner()
    for key, port in (("inkling-q4_k_xl", "8170"), ("inkling-checkpoint", "8171")):
        res = r.invoke(cli.cli, ["run", key, "--no-menu", "--port", port])
        assert res.exit_code == 0, res.output
        assert "group=inkling" in res.output
    assert {p.name: p.group for p in proc.list_running()} == {
        "inkling-q4_k_xl": "inkling", "inkling-checkpoint": "inkling"}


def test_a_directory_models_old_name_still_works(folders, tmp_path):
    m = registry.MODELS_DIR
    _checkpoint(m / "winnow-12b" / "hf-text")
    specs = _specs()
    assert "winnow-12b-hf-text" in specs and "hf-text" not in specs
    assert registry.resolve_key("hf-text", specs)[0] == "winnow-12b-hf-text"
    # "checkpoint" names several models' folders: no old name for them.
    assert registry.resolve_key("checkpoint", specs) == (None, None)
    res = CliRunner().invoke(cli.cli, ["run", "hf-text", "--no-menu", "--port", "8172"])
    assert res.exit_code == 0, res.output
    assert "'hf-text' is now 'winnow-12b-hf-text'" in res.output
    assert proc.find("winnow-12b-hf-text") is not None


def test_rm_takes_one_format_then_the_empty_model_folder(folders):
    m = registry.MODELS_DIR
    r = CliRunner()
    res = r.invoke(cli.cli, ["rm", "inkling-checkpoint", "--yes"])
    assert res.exit_code == 0, res.output
    assert not (m / "inkling" / "checkpoint").exists()
    assert (m / "inkling" / "gguf" / "Inkling-Q4_K_XL.gguf").exists()
    res = r.invoke(cli.cli, ["rm", "inkling-q4_k_xl", "--yes"])
    assert res.exit_code == 0, res.output
    assert not (m / "inkling").exists() and "empty model folder" in res.output


def test_rm_refuses_while_anything_inside_runs(folders):
    m = registry.MODELS_DIR
    # The shared-folder mistake: a GGUF inside a checkpoint folder, the GGUF running.
    _gguf(m / "inkling" / "checkpoint" / "Inkling-Q8_0.gguf")
    r = CliRunner()
    assert r.invoke(cli.cli, ["run", "inkling-q8_0", "--no-menu", "--port",
                              "8173"]).exit_code == 0
    res = r.invoke(cli.cli, ["rm", "inkling-checkpoint", "--yes"])
    assert res.exit_code != 0 and "is running: inkling-q8_0" in res.output
    assert (m / "inkling" / "checkpoint" / "Inkling-Q8_0.gguf").exists()


def test_serving_files_name_a_model_folder(folders):
    specs = _specs()
    assert cli._model_key("detector", specs) == "detector-cv"         # one model in it
    assert cli._model_key("inkling", specs) is None                   # two: say which
    assert cli._model_key("gemma", specs) == "gemma-q4"


def test_download_into_puts_each_format_in_its_subfolder(folders):
    m = registry.MODELS_DIR
    assert cli._download_dir("unsloth/X-GGUF", None, "x", "gguf") == m / "x" / "gguf"
    assert cli._download_dir("org/X", None, "x", "checkpoint") == m / "x" / "checkpoint"
    assert cli._download_dir("onnx-community/X", None, "x", "cv") == m / "x" / "cv"
    assert cli._download_dir("unsloth/X-GGUF", "x", None, "gguf") == m / "x"    # --subdir: as given
    r = CliRunner().invoke(cli.cli, ["download", "a/b", "--into", "x", "--subdir", "y"])
    assert r.exit_code != 0


def test_a_plain_download_picks_the_formats_subfolder(folders):
    m = registry.MODELS_DIR
    for repo, kind in (("unsloth/New-GGUF", "gguf"), ("org/New", "checkpoint"),
                       ("onnx-community/New", "cv")):
        assert cli._download_dir(repo, None, None, kind) == m / "new" / kind
    # Another quant joins the first one, wherever it lies.
    assert cli._download_dir("unsloth/Inkling-GGUF", None, None, "gguf") == m / "inkling" / "gguf"
    assert cli._download_dir("unsloth/Gemma-GGUF", None, None, "gguf") == m / "gemma"
    # A flat folder keeps its format; another format gets its subfolder.
    assert cli._download_dir("google/Gemma", None, None, "checkpoint") == m / "gemma" / "checkpoint"
    _checkpoint(m / "flat-hf")
    assert cli._download_dir("org/Flat-HF", None, None, "checkpoint") == m / "flat-hf"
    assert cli._download_dir("unsloth/Flat-HF-GGUF", None, None, "gguf") == m / "flat-hf" / "gguf"
    _cv_folder(m, "flat-cv")
    assert cli._download_dir("org/flat-cv", None, None, "cv") == m / "flat-cv"


def test_a_download_with_both_layouts_goes_back_to_its_own(folders):
    m = registry.MODELS_DIR
    _gguf(m / "inkling" / "Inkling-Q2.gguf")
    assert cli._download_dir("a/Inkling-GGUF", None, None, "gguf") == m / "inkling" / "gguf"
    cli._write_source(m / "inkling", "b/Inkling-GGUF", ["Inkling-Q2.gguf"])
    assert cli._download_dir("b/Inkling-GGUF", None, None, "gguf") == m / "inkling"
    assert cli._download_dir("a/Inkling-GGUF", None, None, "gguf") == m / "inkling" / "gguf"


def test_an_interrupted_flat_download_resumes_where_it_was(folders):
    m = registry.MODELS_DIR
    (m / "half" / ".cache" / "huggingface" / "download").mkdir(parents=True)
    assert cli._download_dir("org/Half", None, None, "checkpoint") == m / "half"


def test_update_by_repo_finds_the_folder(folders):
    m = registry.MODELS_DIR
    cli._write_source(m / "inkling" / "gguf", "u/Inkling-GGUF", ["Inkling-Q4_K_XL.gguf"])
    cli._write_source(m / "gemma", "u/Gemma-GGUF", ["Gemma-Q4.gguf"])
    assert cli._resolve_update_target("u/Inkling-GGUF")[1] == m / "inkling" / "gguf"
    assert cli._resolve_update_target("u/Gemma-GGUF")[1] == m / "gemma"
    assert cli._resolve_update_target("u/Absent-GGUF")[1] is None


def test_a_new_checkpoint_answers_to_its_folders_name(folders):
    """`download org/X` then `run x` works as it did when X lay right in x/."""
    m = registry.MODELS_DIR
    _checkpoint(m / "qwen3-8b" / "checkpoint")
    specs = _specs()
    assert registry.resolve_key("qwen3-8b", specs)[0] == "qwen3-8b-checkpoint"
    assert registry.resolve_key("inkling", specs) == (None, None)      # two models: say which
    assert registry.resolve_key("gemma", specs) == (None, None)        # a GGUF's name is its file's
    res = CliRunner().invoke(cli.cli, ["run", "qwen3-8b", "--no-menu", "--port", "8174"])
    assert res.exit_code == 0, res.output
    running = {p.name: p.group for p in proc.list_running()}
    assert running["qwen3-8b-checkpoint"] == "qwen3-8b"                # clients' name for it


def test_import_into_a_model_folder(folders, tmp_path):
    src = _cv_folder(tmp_path, "my-det")
    res = CliRunner().invoke(cli.cli, ["import", str(src), "--into", "detector2", "--license", "other", "--json"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout[res.stdout.index("{"):])
    assert out["folder"] == str(registry.MODELS_DIR / "detector2" / "cv")
    assert out["name"] == "detector2-cv"
    assert not any(p.name.startswith(".import") for p in registry.MODELS_DIR.iterdir())
    assert os.path.isdir(registry.MODELS_DIR / "detector2" / "cv")


def test_same_named_ggufs_in_two_model_folders_stay_apart(folders):
    m = registry.MODELS_DIR
    _gguf(m / "qwen3.5-4b" / "gguf" / "qwen3.5-4b-q4_k_m.gguf")
    _gguf(m / "qwen3.5-4b-0.1.0" / "gguf" / "qwen3.5-4b-q4_k_m.gguf")
    _gguf(m / "old-a" / "x-q4.gguf")                   # the flat layout keeps its keys
    _gguf(m / "old-b" / "x-q4.gguf")
    specs = _specs()
    assert {"qwen3.5-4b/qwen3.5-4b-q4_k_m", "qwen3.5-4b-0.1.0/qwen3.5-4b-q4_k_m",
            "old-a/x-q4", "old-b/x-q4"} <= set(specs)
