# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""tools/rdna/recipes: the README index matches the folder, headers cite real files.

The recipes are a flat folder looked up by bare name (``serve_rdna.sh RECIPE=<name>``),
so the README inventory is the one place that lists them. These tests keep that table
honest: a recipe without a row, a row without a recipe, a header that cites a doc or a
test that is not in the tree, and a ``source`` line that names a missing recipe all
fail. ``serve_rdna.sh PRINT=1`` resolves each recipe (a stub venv keeps it off torch
and the GPUs) and its TP, PP and port are compared with the table.
"""

import os
import subprocess
from pathlib import Path

import pytest
import regex as re

REPO = Path(__file__).resolve().parents[3]
LAUNCHER = REPO / "tools/rdna/serve_rdna.sh"
RECIPES = REPO / "tools/rdna/recipes"
README = RECIPES / "README.md"
NAMES = sorted(p.stem for p in RECIPES.glob("*.env"))
ROW = re.compile(r"^\| `([a-z0-9][a-z0-9-]*)` \|(.*)\|\s*$", re.MULTILINE)
CITED = re.compile(r"\b((?:docs|tests|tools|tunableop)/[A-Za-z0-9_./-]*[A-Za-z0-9_])")
SOURCE = re.compile(
    r'^\s*source\s+"\$RDSE_RECIPES/([A-Za-z0-9_-]+)\.env"', re.MULTILINE
)
DROPPED = (
    "HIP_VISIBLE_DEVICES",
    "GPUIDS",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "PCI_BUSES",
    "VENV",
    "MODEL",
    "VIRTUAL_ENV",
)


def inventory():
    """README inventory table: recipe -> (tp, pp, cards, port) as written there."""
    text = README.read_text()
    section = text.split("\n## Inventory\n", 1)[1].split("\n## ", 1)[0]
    rows = {}
    for name, rest in ROW.findall(section):
        cells = [c.strip() for c in rest.split("|")]
        parallel, cards, port = cells[1], cells[2], cells[3]
        tp, pp = re.match(r"(\d+) x (\d+)", parallel).groups()
        rows[name] = (tp, pp, cards, port)
    return rows


def plan(tmp_path, recipe, *extra_args, extra_env=None):
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("#!/bin/sh\nexit 1\n")
    python.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in DROPPED}
    env.update(
        VENV=str(tmp_path / "venv"),
        MODEL="/nonexistent/model",
        GGUF_DIR="/nonexistent/gguf",
        PRINT="1",
    )
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(LAUNCHER), f"RECIPE={recipe}", *extra_args],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        timeout=60,
    )


def test_readme_lists_every_recipe_once():
    text = README.read_text()
    section = text.split("\n## Inventory\n", 1)[1].split("\n## ", 1)[0]
    listed = [name for name, _ in ROW.findall(section)]
    assert sorted(listed) == NAMES
    assert len(listed) == len(set(listed))


@pytest.mark.parametrize("recipe", NAMES)
def test_header_cites_existing_files(recipe):
    text = (RECIPES / f"{recipe}.env").read_text()
    comments = "\n".join(
        line for line in text.splitlines() if line.lstrip().startswith("#")
    )
    missing = [
        path
        for path in CITED.findall(comments)
        if not (REPO / path).exists() and "*" not in path
    ]
    assert not missing, f"{recipe}.env cites files that are not in the tree: {missing}"


@pytest.mark.parametrize("recipe", NAMES)
def test_source_chain_resolves(recipe):
    text = (RECIPES / f"{recipe}.env").read_text()
    for base in SOURCE.findall(text):
        assert (RECIPES / f"{base}.env").is_file(), f"{recipe}.env sources {base}"


@pytest.mark.parametrize("recipe", NAMES)
def test_table_matches_the_resolved_plan(tmp_path, recipe):
    tp, pp, cards, port = inventory()[recipe]
    assert int(tp) * int(pp) == int(cards)
    result = plan(tmp_path, recipe)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert f"'--tensor-parallel-size' '{tp}'" in out
    if int(pp) > 1:
        assert f"'--pipeline-parallel-size' '{pp}'" in out
    else:
        assert "'--pipeline-parallel-size'" not in out
    assert f"'--port' '{port}'" in out


def test_unknown_recipe_lists_the_folder(tmp_path):
    result = plan(tmp_path, "no-such-recipe")
    assert result.returncode == 2
    assert 'unknown recipe "no-such-recipe"' in result.stderr
    for name in NAMES:
        assert f"  - {name}\n" in result.stderr


def test_flashnext_w8a8_mtp4_emits_dynamic_schedule_and_split_cg_sizes(tmp_path):
    import json
    import shlex

    result = plan(tmp_path, "flashnext-w8a8-mtp4")
    assert result.returncode == 0, result.stderr
    cmd_line = [
        line for line in result.stdout.splitlines() if "'--speculative-config'" in line
    ][-1]
    tokens = shlex.split(cmd_line)
    spec = json.loads(tokens[tokens.index("--speculative-config") + 1])
    comp = json.loads(tokens[tokens.index("--compilation-config") + 1])

    assert spec["method"] == "mtp"
    assert spec["num_speculative_tokens"] == 4
    assert spec["num_speculative_tokens_per_batch_size"] == [[1, 8, 4]]
    assert spec["speculator_options"] == {"adaptive_k": {}}
    assert comp["decode_cudagraph_capture_request_sizes"] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert comp["prefill_cudagraph_capture_token_sizes"] == [
        4,
        8,
        12,
        16,
        24,
        32,
        192,
        256,
        320,
        448,
        576,
    ]
    assert "cudagraph_capture_sizes" not in comp
    assert "index_share_for_mtp_iteration" not in spec


def test_flashnext_w8a8_mtp4_adaptive_and_index_share_toggles(tmp_path):
    import json
    import shlex

    def _parse_spec(result):
        assert result.returncode == 0, result.stderr
        cmd_line = [
            line
            for line in result.stdout.splitlines()
            if "'--speculative-config'" in line
        ][-1]
        tokens = shlex.split(cmd_line)
        return json.loads(tokens[tokens.index("--speculative-config") + 1])

    # Static rollback restores the tiered batch-size schedule without adaptive_k.
    static_res = plan(tmp_path, "flashnext-w8a8-mtp4", "MTP_DYNAMIC_MODE=static")
    static_spec = _parse_spec(static_res)
    assert static_spec["num_speculative_tokens_per_batch_size"] == [
        [1, 2, 4],
        [3, 4, 3],
        [5, 8, 2],
    ]
    assert "speculator_options" not in static_spec
    assert "index_share_for_mtp_iteration" not in static_spec

    # Opt-in index_share works via trailing KEY=val and env var without exporting
    # VLLM_RDNA_MTP_INDEX_SHARE into the child vLLM environment.
    for res in (
        plan(tmp_path, "flashnext-w8a8-mtp4", "VLLM_RDNA_MTP_INDEX_SHARE=1"),
        plan(
            tmp_path,
            "flashnext-w8a8-mtp4",
            extra_env={"VLLM_RDNA_MTP_INDEX_SHARE": "1"},
        ),
    ):
        spec = _parse_spec(res)
        assert spec["method"] == "mtp"
        assert spec["num_speculative_tokens"] == 4
        assert spec["num_speculative_tokens_per_batch_size"] == [[1, 8, 4]]
        assert spec["speculator_options"] == {"adaptive_k": {}}
        assert spec["index_share_for_mtp_iteration"] is True
        assert "VLLM_RDNA_MTP_INDEX_SHARE" not in res.stdout

    bad = plan(tmp_path, "flashnext-w8a8-mtp4", "MTP_DYNAMIC_MODE=bogus")
    assert bad.returncode != 0
    assert "MTP_DYNAMIC_MODE" in bad.stderr

    bad_idx = plan(tmp_path, "flashnext-w8a8-mtp4", "VLLM_RDNA_MTP_INDEX_SHARE=2")
    assert bad_idx.returncode != 0
    assert "VLLM_RDNA_MTP_INDEX_SHARE" in bad_idx.stderr
