# SPDX-FileCopyrightText: © 2026 Olof Johansson <olof@lixom.net>
# SPDX-License-Identifier: Apache-2.0
"""SDPAProgramConfig.fp32_dest_streaming: prefill SDPA with fp32 dest accumulation on the streaming kernel.

The opt-in path is a different kernel from the legacy fp32 one (other math order), so it is checked against a
float64 reference: its error must be no worse than the legacy kernel's on the same inputs (with a little slack
for bf16 output rounding) and small in absolute terms. Causal SDPA and paged chunked SDPA at a GQA 32/8,
head_dim 128 shape, with 64- and 256-wide chunks.
"""
import pytest
import torch

import ttnn


def reference(q, k, v, start, scale):
    nh, C = q.shape[1], q.shape[2]
    g = nh // k.shape[1]
    mask = torch.arange(start + C)[None, :] <= (start + torch.arange(C))[:, None]
    out = torch.empty(q.shape, dtype=torch.float64)
    for h in range(nh):
        s = (q[0, h].double() @ k[0, h // g, : start + C].double().T) * scale
        out[0, h] = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1) @ v[0, h // g, : start + C].double()
    return out


def rel_rms(x, ref):
    return ((x.double() - ref).pow(2).mean() / ref.pow(2).mean()).sqrt().item()


@pytest.mark.parametrize(
    "start, chunk, chunk_size",
    [(0, 512, 64), (0, 2048, 256), (1024, 1024, 64), (2048, 2048, 256)],
    ids=["causal-512-c64", "causal-2048-c256", "paged-1024+1024-c64", "paged-2048+2048-c256"],
)
@pytest.mark.parametrize("sharp", [1.0, 4.0], ids=["q1", "q4"])
def test_sdpa_prefill_fp32_streaming(device, start, chunk, chunk_size, sharp):
    nh, nkv, d, bs = 32, 8, 128, 32
    total = start + chunk
    scale = d**-0.5
    torch.manual_seed(0)
    q = (torch.randn(1, nh, chunk, d) * sharp).bfloat16()
    k = torch.randn(1, nkv, total, d).bfloat16()
    v = torch.randn(1, nkv, total, d).bfloat16()
    ref = reference(q, k, v, start, scale)

    grid = device.compute_with_storage_grid_size()
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    dram = ttnn.DRAM_MEMORY_CONFIG
    tq = ttnn.from_torch(q, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)
    if start:
        nb = total // bs
        kp = k[0].reshape(nkv, nb, bs, d).permute(1, 0, 2, 3).contiguous()
        vp = v[0].reshape(nkv, nb, bs, d).permute(1, 0, 2, 3).contiguous()
        tk = ttnn.from_torch(kp, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        tv = ttnn.from_torch(vp, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        pt = ttnn.from_torch(torch.arange(nb, dtype=torch.int32).reshape(1, nb), device=device, dtype=ttnn.int32)
    else:
        tk = ttnn.from_torch(k, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        tv = ttnn.from_torch(v, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)

    def run(stream):
        cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            exp_approx_mode=False,
            q_chunk_size=chunk_size,
            k_chunk_size=chunk_size,
            fp32_dest_streaming=stream,
        )
        if start:
            out = ttnn.transformer.chunked_scaled_dot_product_attention(
                input_tensor_q=tq,
                input_tensor_k=tk,
                input_tensor_v=tv,
                page_table_tensor=pt,
                chunk_start_idx=start,
                compute_kernel_config=ckc,
                program_config=cfg,
            )
        else:
            out = ttnn.transformer.scaled_dot_product_attention(
                tq, tk, tv, is_causal=True, scale=scale, compute_kernel_config=ckc, program_config=cfg
            )
        return ttnn.to_torch(out).float()

    legacy, stream = run(False), run(True)
    err_legacy, err_stream = rel_rms(legacy, ref), rel_rms(stream, ref)
    assert torch.isfinite(stream).all()
    assert err_stream < 0.01, f"fp32 streaming rel RMS {err_stream:.4g}"
    assert err_stream <= 1.25 * err_legacy + 1e-4, f"fp32 streaming {err_stream:.4g} vs legacy {err_legacy:.4g}"
