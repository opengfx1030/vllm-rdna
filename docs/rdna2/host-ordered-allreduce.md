# Rank-ordered all-reduce through host memory (gfx10x, no P2P)

Switch: `VLLM_RDNA_HOST_AR=1` (default off). Kernel: `csrc/rocm/rdna_host_allreduce.cu`.
Wrapper: `vllm/distributed/device_communicators/rdna_host_all_reduce.py`.
Test: `tests/distributed/test_rdna_host_all_reduce.py`.

## Why

`rdna_ar` (`VLLM_RDNA_AR`) pushes partials into the peers' VRAM. It needs GPU P2P and covers messages up to its one-shot gate (64 KiB by default). Without P2P, every all-reduce goes to RCCL.

That's our setup: 4x V620 on kernel 6.8 with P2P off, because cross-process dmabuf mappings caused KFD eviction storms. There, RCCL's ring has two problems:

- **It's slow.** In a DeepSeek V4.1 decode profile (TP4, 12-token steps), `ncclDevKernel_Generic` took 3.2 s of 8.0 s GPU time, about 3.3 ms per call.
- **The bits depend on the message size.** The same rows reduced in a different batch round differently.

## How

Each TP group shares one POSIX shared-memory segment, which every rank registers as mapped pinned memory. One call is four small kernels on the current stream:

1. Wait until the slot set is free.
2. Store this rank's partial into its slot.
3. Raise `ready`, then wait for every peer's `ready`.
4. Sum `((x0 + x1) + x2) + ...` in rank order, reading the peers' slots over PCIe. Then raise `done`.

The call counter lives in device memory and nothing per call comes from the host, so the call can be captured in a CUDA/HIP graph. Two slot sets alternate, so call n+1 can start while a slow peer is still reading call n.

## Numerics

The sum runs in rank order and is rounded to the value dtype after every add, like a chain of `torch.add_`. Every rank gets the same bits, independent of timing and message size. The result is not bit-equal to RCCL, so turning this on changes numerics. That puts it under the quality gate, not the token-exact gate.

## Scope

- fp32, bf16 and fp16.
- 2 to 8 ranks.
- Contiguous messages whose size is a multiple of 16 bytes, up to `VLLM_RDNA_HOST_AR_SLOT_MB` (default 32).

Messages that `rdna_ar` takes keep going to `rdna_ar`, and anything else keeps its existing path. RAM cost is `2 * world * slot` per group, 256 MiB for TP4.

## Failure handling

Every wait is bounded by `VLLM_RDNA_HOST_AR_TIMEOUT_S` (default 600). A timeout sets a device flag, and the call returns wrong values instead of hanging the GPU. The flag is copied to the host without a sync. `rdna_host_ar_check()`, which runs once per engine step next to `rdna_ar_check()`, raises on the following step.

## Measurements (out-of-tree version, world 4, bf16/fp32)

This is the same protocol and arithmetic, and it has been in production on our DeepSeek V4 Flash server (4x V620, TP4, P2P off) since 2026-11-12. There it replaced an earlier host-copy exchange (device-to-host copy, CPU barrier, host-to-device copy) for the decode reduces, first eager, then in-graph. Across the two steps, c=1 decode went from 27.0 to 30.1 tok/s and c=3 from 51.0 to 57.1, and 44,416 reduces were self-checked bitwise against the ordered sum. These figures are from that runtime, not a receipt of this branch, and the RCCL baseline isn't measured here. fp16, and world sizes other than 4, are new here.
