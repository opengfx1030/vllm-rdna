# RDNA serving recipes

Each `<name>.env` here is one serving configuration for
[`tools/rdna/serve_rdna.sh`](../serve_rdna.sh): shell `KEY=value` lines holding
only that configuration's deltas. The launcher owns the shared machinery (tree,
venv, ROCm, TunableOp profile, GPU selection, cache root, stale-process
teardown, the common vLLM environment block, capture ladder and argument
assembly).

```bash
bash tools/rdna/serve_rdna.sh RECIPE=<name> MODEL=/path/to/checkpoint [KEY=value ...]
PRINT=1 bash tools/rdna/serve_rdna.sh RECIPE=<name> MODEL=/path/to/checkpoint
```

`PRINT=1` assembles the environment, the TunableOp profile and the exact
command without launching. Precedence, lowest to highest: recipe defaults,
caller environment, trailing `KEY=value` arguments. The reference for every
key, with the measured numbers behind it, is
[`docs/rdna/serving.md`](../../../docs/rdna/serving.md).

## Layout and lookup rules

The directory is flat on purpose. The launcher resolves
`$RDSE_RECIPES/<name>.env`, rejects a name containing `/` or `..`, and a recipe
builds on another with `source "$RDSE_RECIPES/<name>.env"` (the launcher follows
those chains to snapshot the caller's overrides). Docs, tests, launcher wrappers
and recorded benchmark commands all name recipes by this bare name, so a recipe
is not moved into a subfolder or renamed without migrating every one of those
references.

## Naming convention

`<model>-<variant>`, lowercase, dash separated:

- `<model>` is the model family: `27b`, `flashnext`, `inkling2-mini`,
  `qwen4-35b`, `dsv4-flash`.
- `<variant>` is a sequence of the tokens that distinguish the recipe from its
  siblings, in this order: checkpoint format (`awq`, `exl3`, `gguf`, `hi2`,
  `leapquant`), parallelism (`tp<N>`, `pp<N>`, `tp4pp2`), speculation (`mtp0`,
  `mtp2`, `dflash2`, `dspark`, `dspark-adaptive`).
- A parallelism token is written whenever the model has recipes at more than one
  size (`inkling2-mini-tp1/2/4`, `27b-hi2-tp2`) and omitted when the model's one
  layout is the default (`flashnext-mtp2` is TP=4).
- A recipe that only changes a few keys of another sources it
  (`inkling2-mini-tp1-dspark` sources `inkling2-mini-tp1`) and carries the
  parent's name plus one token.

Two names predate the convention and are kept because launchers, docs and bench
commands use them:

| Name | What it is |
| --- | --- |
| `flashnext` | Flash-Next AWQ-W4A16, no MTP, with the agentic tool/reasoning stack, port 18094 on `0.0.0.0`, 6 sequences; `flashnext-mtp0` is the same model and speculation setting with the public defaults |
| `full` | Qwen3.8-27B AWQ-INT4 at TP=2 with breakable `FULL_AND_PIECEWISE` graphs ("full HIP"); the TP=4 sibling is `27b-awq` |

## Inventory

Values are the launcher's resolved plan (`PRINT=1`) with no overrides. `MAXLEN`
"model" means no `--max-model-len` (the model's own context). Cards is `TP` times
`PP`; the default device list is `0,1,2,3` and is overridden with
`HIP_VISIBLE_DEVICES`, `GPUIDS` or `PCI_BUSES`. Alternatives of one model share a
port on purpose: only one runs on a given set of cards at a time.

| Recipe | Model | TP x PP | Cards | Port | MAXLEN | SEQS | Speculation | Key switches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `27b-awq` | Qwen3.8-27B AWQ-INT4 | 4 x 1 | 4 | 18210 | model | 8 | none | W4A8 prefill, FA-RDNA2, prefix caching, 1024-token blocks |
| `27b-awq-tp1-rust` | Qwen3.8-27B AWQ-INT4 (TP=1+Rust) | 1 x 1 | 1 | 18210 | 262144 | 8 | MTP=2 | sources `27b-awq-tp2-w4a8`, `TP=1`, selective W4A8, dense INT8 `lm_head`, `int4_fp16_block` KV, `RUST_FRONTEND=1` |
| `27b-awq-tp2-w4a16` | Qwen3.8-27B AWQ-INT4 | 2 x 1 | 2 | 18210 | 262144 | 8 | none | TP=2 W4A16, hwq=4, 1 MiB one-shot AR, runtime dispatch, 27B switches |
| `27b-awq-tp2-w4a8` | Qwen3.8-27B AWQ-INT4 | 2 x 1 | 2 | 18210 | 262144 | 8 | none | sources `27b-awq-tp2-w4a16`, selective W4A8 (`M >= 96`, skip down) |
| `27b-awq-tp2-w8a8` | Qwen3.8-27B AWQ-INT4 (W8A8) | 2 x 1 | 2 | 18210 | 131072 | 8 | none | sources `27b-awq-tp2-w4a16`, `gemm_w8a8_i8_rdna2` prefill + dense INT8 |
| `27b-awq-tp2-rust` | Qwen3.8-27B AWQ-INT4 (W8A8+Rust) | 2 x 1 | 2 | 18210 | 262144 | 8 | MTP=2 | sources `27b-awq-tp2-w8a8`, `int4_fp16_block` KV (`BLOCK_SIZE=2048`), `RUST_FRONTEND=1` |
| `27b-exl3` | Qwen3.8-27B EXL3 3.00 bpw, codebook `mul1` | 4 x 1 | 4 | 18105 | 20480 | 8 | none | `SERVE_ENTRY=api`, FA-RDNA2, decode-stall cap 250 ms |
| `27b-hi2-tp1-rust` | Qwen3.8-27B HI2 3.0 bpw (TP=1+Rust) | 1 x 1 | 1 | 18211 | 262144 | 8 | MTP=2 | sources `27b-hi2-tp2`, `TP=1`, TP=1 HIP dense GEMM, dense INT8 `lm_head`, `int4_fp16_block` KV, `RUST_FRONTEND=1` |
| `27b-hi2-tp2` | Qwen3.8-27B HI2 3.0 bpw (`rdna_hint_flex`) | 2 x 1 | 2 | 18211 | 262144 | 8 | none | HI2 switch table, TunableOp profile `rocm7.14-rocblas5.5-hi2-27b-tp2` |
| `27b-hi2-tp2-mtp2` | same | 2 x 1 | 2 | 18211 | 262144 | 8 | MTP=2 | `27b-hi2-tp2` with `MTP=2` only |
| `full` | Qwen3.8-27B AWQ-INT4 | 2 x 1 | 2 | 18094 | 200000 | 6 | none | `ATTN=none`, GQA subgroup prefill, 16-token blocks, `HOST` empty |
| `dsv4-flash` | DeepSeek-V4-Flash K128 (fp8 dense, MXFP4 experts) | 4 x 1 | 4 | 18300 | 32768 | 8 | none | fp8 KV, breakable graphs, `ATTN=none` |
| `flashnext` | Flash-Next AWQ-W4A16 | 4 x 1 (EP4) | 4 | 18094 | model | 6 | none | tool/reasoning parsers, `HOST=0.0.0.0` |
| `flashnext-mtp0` | Flash-Next AWQ-W4A16 | 4 x 1 (EP4) | 4 | 18096 | 262144 | 8 | none | plain decode |
| `flashnext-mtp2` | Flash-Next AWQ-W4A16 | 4 x 1 (EP4) | 4 | 18096 | 262144 | 8 | MTP=2 | spec decode, decode-stall cap |
| `flashnext-w8a8-mtp2` | Flash-Next AWQ-W4A16 + opt-in INT8 W8A8 | 4 x 1 (EP4) | 4 | 18096 | 262144 | 8 | MTP=2 | `VLLM_RDNA_DENSE_INT8*`, `VLLM_RDNA_HC_W8A8_*`, `VLLM_RDNA_W8A8_ROT=full`, `VLLM_RDNA_W8A8_EXCLUDE=lm_head` |
| `flashnext-w8a8-mtp4` | Flash-Next AWQ-W4A16 + opt-in INT8 W8A8 | 4 x 1 (EP4) | 4 | 18096 | 262144 | 8 | MTP=4 (adaptive K∈[2,4]) | sources `flashnext-w8a8-mtp2`, `MTP=4`, `MTP_DYNAMIC_MODE=adaptive` (`static` rollback `[[1,2,4],[3,4,3],[5,8,2]]`), `DECODE_STALL_MS=285`, `DECODE_SHARE=0.20`, split CG (`1..8` decode, `4..1056` prefill) |
| `flashnext-tp4-w8a8-rust` | Flash-Next AWQ-W4A16 (TP=4 W8A8+Rust) | 4 x 1 (EP4) | 4 | 18097 | 262144 | 8 | MTP=2 | sources `flashnext-w8a8-mtp2`, `language-model-only`, `int8_fp16_block` KV, `MAXBAT=4096`, `RUST_FRONTEND=1` |
| `flashnext-tp2-w8a8-offload-rust` | Flash-Next AWQ-W4A16 (TP=2 offload W8A8+Rust) | 2 x 1 (EP2) | 2 | 18766 | 262144 | 8 | MTP=2 | sources `flashnext-w8a8-mtp2`, `TP=2`, `--monokernel` expert cache (80/256 slots), dense/HC W8A8, `MAXBAT=4096`, `KV=6442450944`, `RUST_FRONTEND=1` |
| `flashnext-dflash2` | Flash-Next AWQ-W4A16 + Inco DFlash2 drafter | 4 x 1 (EP4) | 4 | 18096 | 262144 | 8 | DFlash2, `DFLASH_TOKENS=3` | `--monokernel`, drafter downloaded beforehand |
| `flashnext-leapquant-mtp2` | Flash-Next AWQ-W4A16 | 4 x 1 (EP4) | 4 | 18096 | 262144 | 8 | MTP=2 | `REPLAYSSM_STATE_DTYPE=leapquant` (lossy INT8 GDN state), `--monokernel` |
| `flashnext-exl3` | Flash-Next EXL3 | 4 x 1 (EP4) | 4 | 18094 | model | 6 | none | `PLE=exl3`, `HOST=0.0.0.0`, tool/reasoning parsers |
| `flashnext-fitq-dflash2` | Flash-Next FITQ v1 + DFlash2 drafter | 4 x 1 (EP4) | 4 | 18096 | 262144 | 8 | DFlash2, `DFLASH_TOKENS=3` | `--load-format auto`, `RDNA_DFLASH2_DRAFT_BF16=1`, UVA `int8row` PLE |
| `flashnext-fitq-mtp0` | Flash-Next FITQ v1 3.90 bpw | 4 x 1 (EP4) | 4 | 18096 | 262144 | 8 | none | `--load-format fitq`, rank-local UVA `int8row` PLE |
| `flashnext-gguf-mtp0` | Flash-Next UD-Q4_K_XL GGUF | 4 x 1 | 4 | 18096 | 32768 | 8 | none | needs `GGUF_DIR` and the gguf plugin fork |
| `flashnext-pp3` | Flash-Next AWQ-W4A16 | 1 x 3 | 3 | 18096 | 262144 | 8 | none | partition 16,16,16, dense INT8 only, `KV=auto` |
| `flashnext-pp3-mtp2` | Flash-Next AWQ-W4A16 | 1 x 3 | 3 | 18097 | 262144 | 4 | MTP=2 | partition 17,17,14, needs the W4A16 drafter checkpoint |
| `flashnext-tp4pp2-mtp2` | Flash-Next AWQ-W4A16 | 4 x 2 (EP4) | 8 | 18099 | 262144 | 8 | MTP=2 | `PCI_BUSES` of the eight-card reference box |
| `flashnext-tp8-mtp2` | Flash-Next AWQ-W4A16 | 8 x 1 (EP8) | 8 | 18098 | 262144 | 8 | MTP=2 | `PCI_BUSES` of the eight-card reference box |
| `hy4-flash-hi2-tp4-rust` | HYV4-Flash HI2 v4.1 3.5 bpw (TP=4+Rust) | 4 x 1 | 4 | 18297 | 262144 | 8 | DFly (`N=5`, `DFLY=0` to disable) | HI2 v4.1 A8 sdot4 clamped SwiGLU, UVA INT8 Engram, `ATTN=fa` + `sparse_mla_fp16_rdna2` (zero Triton), dense INT8 W8A16 (`kv_b_proj`/`lm_head`/`dfly` FP16), `GMEM=0.955`, `RUST_FRONTEND=1` |
| `inkling2-hi2-tp1` | Inkling-2-Mini HI2 3.5 bpw | 1 x 1 | 1 | 18226 | 262144 | 16 | none | HI2 v4.1 A8 sdot4 MoE (`VLLM_RDNA2_HI2_ACT_MODE=a8` or `a16`), `ATTN=none`, prefix caching, 1 image/prompt |
| `inkling2-hi2-tp1-dspark` | Inkling-2-Mini HI2 3.5 bpw | 1 x 1 | 1 | 18226 | 194000 | 16 | DSpark, 7 drafted, 2 verified (`b<=2`), off at `b>=3` | sources `inkling2-hi2-tp1`; `ADAPTIVE=1` (`MAXLEN=180000`) + optional `DRAFT_VOCAB` |
| `inkling2-hi2-tp1-rust` | Inkling-2-Mini HI2 3.5 bpw (TP=1+Rust) | 1 x 1 | 1 | 18226 | 180000 | 16 | DSpark `ADAPTIVE=1` (`<=7` at `b=1`, `<=2` at `b=2`) | sources `inkling2-hi2-tp1-dspark`; `ADAPTIVE=1` default (`ADAPTIVE=0`/`DSPARK=0` switches), `language-model-only`, `RUST_FRONTEND=1` |
| `inkling2-hi2-tp2` | Inkling-2-Mini HI2 3.5 bpw | 2 x 1 | 2 | 18227 | 760000 | 8 | DSpark, 7 drafted, 2 verified (`b<=2`), off at `b>=3` | HI2 v4.1 A8 sdot4 + TP=2 128-tile overlap slicing, one-shot HIP AR, `ADAPTIVE=1` (`720000`) / `DSPARK=0` (`1048576`) |
| `inkling2-hi2-tp2-rust` | Inkling-2-Mini HI2 3.5 bpw (TP=2+Rust) | 2 x 1 | 2 | 18227 | 760000 | 8 | DSpark, 7 drafted, 2 verified (`b<=2`), off at `b>=3` | sources `inkling2-hi2-tp2`; `language-model-only`, `RUST_FRONTEND=1` |
| `inkling2-hi2-tp8-rust` | Inkling-2-Mini HI2 3.5 bpw (TP=8+Rust) | 8 x 1 | 8 | 18228 | 1048576 | 16 | DSpark `ADAPTIVE=1` (`<=7` at `b<=2`, off at `b>=3`) | HI2 TP=8 (`moe_granule=8`, 128-tile overlap, `nh=3` sink stride 4), `rdna_ar` (`128 KiB` + `HIER=1` `0,1,2,3\|4,5,6,7` `1024 KiB`), `ADAPTIVE=1` default (`ADAPTIVE=0`/`DSPARK=0`), `language-model-only`, `RUST_FRONTEND=1` |
| `inkling2-mini-tp1` | Inkling-2-Mini | 1 x 1 | 1 | 18221 | 194000 | 16 | none | `ATTN=none`, one image per prompt, `prompt-tokens-details`, no TunableOp |
| `inkling2-mini-tp1-dspark` | Inkling-2-Mini | 1 x 1 | 1 | 18221 | 135000 | 16 | DSpark, 7 drafted, 2 verified (`b<=2`), off at `b>=3` | sources `inkling2-mini-tp1`; `ADAPTIVE=1` (`MAXLEN=125000`) + optional `DRAFT_VOCAB` built in |
| `inkling2-mini-tp1-offload` | Inkling-2-Mini | 1 x 1 | 1 | 18221 | 65536 | 8 | none (`DSPARK=1` optional) | sources `inkling2-mini-tp1`; TP=1 MoE expert offload (`EXPERT_SLOTS=48`, 16 GiB & 32 GiB unified; `MAXLEN=450000` on 32 GiB) |
| `inkling2-mini-tp2` | Inkling-2-Mini | 2 x 1 | 2 | 18222 | 760000 | 8 | DSpark, 7 drafted, 2 verified (`b<=2`), off at `b>=3` | one-shot HIP all-reduce, `MAXBAT=1024`; `ADAPTIVE=1` (`720000`) / `DRAFT_VOCAB`, `DSPARK=0` for 1M ctx |
| `inkling2-mini-tp4` | Inkling-2-Mini | 4 x 1 | 4 | 18223 | 1048576 | 8 | DSpark, 7 drafted, 2 verified (`b<=2`), off at `b>=3` | one-shot HIP all-reduce, 4096-tok prefill, full 1M ctx fits; `ADAPTIVE=1` / `DRAFT_VOCAB` / `DSPARK=0` |
| `nemochonk-mxfp4` | NemoChonk-95B-Nano (Mistral5, fp16 trunk) | 2 x 1 | 2 | 18230 | 32768 | 8 | MTP=0 (v1) | native MXFP4 experts (all-resident, `VLLM_MISTRAL5_MOE_OFFLOAD_SLOTS=0`, GMEM 0.93), FA-RDNA2, fp8_ds_mla latent KV, `P2P=0` host-SHM RCCL, breakable-graph capture, LM-only + `reasoning:mistral` chat render fix |
| `qwen4-35b-hi2-tp1` | Qwen4-35B-A3B HI2 v5.0 (~4 bpw) | 1 x 1 | 1 | 18120 | 65536 | 8 | MTP=2 | sources `qwen4-35b-mtp2`, `TP=1`, `RDNA_AR=0`, `TUNABLEOP=0`, vision (`vision-cap`, HIP ViT), auto `tokenizer-compat`, `PLE=bf16\|engram-disk\|hi2-disk` |
| `qwen4-35b-hi2-tp2` | Qwen4-35B-A3B HI2 v5.0 (~4 bpw) | 2 x 1 (EP2) | 2 | 18120 | 65536 | 8 | MTP=2 | sources `qwen4-35b-mtp2`, `TP=2` (`EP=2`), `RDNA_AR=1` (256 KiB), `TUNABLEOP=0`, vision (`vision-cap`, HIP ViT), auto `tokenizer-compat`, `PLE=bf16\|engram-disk\|hi2-disk` |
| `qwen4-35b-mtp0` | Qwen4-35B-A3B BF16->FP16 | 4 x 1 (EP4) | 4 | 18120 | 65536 | 8 | none | native HIP GDN/QSA/HC/SE + dense HIP prefill GEMM, `RDNA_AR=1` (64 KiB), vision (`vision-cap`), `PLE=bf16` |
| `qwen4-35b-mtp2` | Qwen4-35B-A3B BF16->FP16 | 4 x 1 (EP4) | 4 | 18120 | 65536 | 8 | MTP=2 | same as `qwen4-35b-mtp0` + MTP=2 (`256 KiB` AR, `GEMV_F16_MAX_M=24`, `LM_HEAD_GEMV_MAX_M=16`) |

The three `flashnext-pp3*`, `flashnext-tp4pp2-mtp2` and `flashnext-tp8-mtp2`
recipes assume cards of 29.98 GiB (V620). The two recipes with `PCI_BUSES` carry
the bus numbers of the reference eight-card box: on another host set `PCI_BUSES`
(rank order) or `HIP_VISIBLE_DEVICES` after `RECIPE=`.

## Launcher wrappers

The old per-model launcher scripts forward to `serve_rdna.sh` with a fixed
recipe: `serve_gfx1030_27b_dense.sh` (`27b-awq`), `serve_gfx1030_exl3_27b.sh`
(`27b-exl3`), `serve_gfx1030_flashnext.sh` (`flashnext`),
`serve_gfx1030_flashnext_mtp.sh` (`flashnext-mtp2`) and `serve_gfx1030_full.sh`
(`full`).

## Adding or changing a recipe

1. Name it after the convention above and write only the deltas; start the
   header with what the configuration is and cite only files that exist.
2. Add a row to the inventory table. The test
   `tests/tools/rdna/test_recipe_index.py` fails when a recipe and its row do not
   match, when a header cites a missing `docs/`, `tests/`, `tools/` or
   `tunableop/` file, or when a `source` line names a missing recipe.
3. Check the plan: `PRINT=1 bash tools/rdna/serve_rdna.sh RECIPE=<name> MODEL=/path`.
