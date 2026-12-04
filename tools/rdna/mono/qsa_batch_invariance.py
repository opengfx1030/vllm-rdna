# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-invariance probe for the QSA indexer scoring and sparse attention.

Scores/attends each decode row alone and inside a batch of requests with
different context lengths, on the HIP (VLLM_RDNA_QSA_HIP) and Triton paths,
and reports whether a row's result depends on the batch it rides in.

  HIP_VISIBLE_DEVICES=<one gpu> python tools/rdna/mono/qsa_batch_invariance.py
"""

import torch

from vllm.models.qwen4_exp.amd.ops import qsa, qsa_rdna2

DEV = "cuda"
torch.manual_seed(0)
RATIO, PAGE, IDX_D, ATT_D, HEADS, TOPK = 4, 64, 128, 256, 4, 2048
LENS = [700, 3000, 9000, 1500, 20000, 5000, 12000, 33000]


def paged(lens_tokens, page, width, d):
    pages_per = [-(-n // page) for n in lens_tokens]
    total = sum(pages_per) + 1
    cache = (torch.randn(total, page, 1, d, device=DEV) * 0.5).half()
    table = torch.full((len(lens_tokens), max(pages_per)), -1, dtype=torch.int32)
    perm = torch.randperm(total - 1) + 1
    o = 0
    for r, n in enumerate(pages_per):
        table[r, :n] = perm[o : o + n].int()
        o += n
    return cache, table.to(DEV)


def mqa(path, q, kc, table, t2r, pos, seq, cols):
    real = qsa_rdna2.qsa_use_rdna2
    qsa_rdna2.qsa_use_rdna2 = (lambda *a: True) if path == "hip" else (lambda *a: False)
    try:
        lg, vis = qsa.qsa_mqa_paged(q, kc, table, t2r, pos, seq, RATIO, cols, 0.25)
    finally:
        qsa_rdna2.qsa_use_rdna2 = real
    return lg, vis


def attn(path, q, kc, vc, idx, table, t2r):
    real = qsa_rdna2.qsa_use_rdna2
    qsa_rdna2.qsa_use_rdna2 = (lambda *a: True) if path == "hip" else (lambda *a: False)
    try:
        return qsa.qsa_sparse_paged_attention(q, kc, vc, idx, table, t2r)
    finally:
        qsa_rdna2.qsa_use_rdna2 = real


def main():
    n = len(LENS)
    comp = [L // RATIO for L in LENS]
    ikc, itab = paged(comp, PAGE, None, IDX_D)
    iq = (torch.randn(n, HEADS, IDX_D, device=DEV) * 0.5).half()
    pos = torch.tensor([L - 1 for L in LENS], device=DEV)
    seq = torch.tensor(LENS, device=DEV)
    t2r = torch.arange(n, dtype=torch.int32, device=DEV)
    cols = itab.shape[1] * PAGE
    akc, atab = paged(LENS, PAGE, None, ATT_D)
    avc = (torch.randn_like(akc.float()) * 0.5).half()
    aq = (torch.randn(n, HEADS, ATT_D, device=DEV) * 0.5).half()
    idx = torch.full((n, TOPK), -1, dtype=torch.int32, device=DEV)
    for r, L in enumerate(LENS):
        k = min(TOPK, L)
        idx[r, :k] = torch.randperm(L, device=DEV)[:k].sort().values.int()

    for path in ("triton", "hip"):
        lg_b, vis_b = mqa(path, iq, ikc, itab, t2r, pos, seq, cols)
        out_b = attn(path, aq, akc, avc, idx, atab, t2r)
        worst_l = worst_a = 0.0
        flips = 0
        for r in range(n):
            sl = slice(r, r + 1)
            one = torch.zeros(1, dtype=torch.int32, device=DEV)
            lg_s, vis_s = mqa(
                path, iq[sl], ikc, itab[sl], one, pos[sl], seq[sl], itab.shape[1] * PAGE
            )
            v = int(vis_s[0])
            assert v == int(vis_b[r])
            dl = (lg_s[0, :v] - lg_b[r, :v]).abs().max().item() if v else 0.0
            worst_l = max(worst_l, dl)
            k = min(TOPK // RATIO, v)
            a = set(lg_s[0, :v].topk(k).indices.tolist())
            b = set(lg_b[r, :v].topk(k).indices.tolist())
            flips += len(a ^ b) // 2
            o_s = attn(path, aq[sl], akc, avc, idx[sl], atab[sl], one)
            worst_a = max(worst_a, (o_s[0] - out_b[r]).abs().max().item())
        print(
            f"{path:6s} indexer logits solo-vs-batch max|d| {worst_l:.3e}, "
            f"top-k blocks changed {flips}; sparse attn max|d| {worst_a:.3e}"
        )


if __name__ == "__main__":
    main()
