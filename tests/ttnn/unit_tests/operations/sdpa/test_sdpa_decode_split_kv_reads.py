# SPDX-FileCopyrightText: © 2026 Olof Johansson <olof@lixom.net>
# SPDX-License-Identifier: Apache-2.0
"""Paged SDPA decode with SDPAProgramConfig(split_kv_reads=True): V is read on the writer's NoC instead of the
reader's. It moves data only, so the output must be bit-identical to the default program."""

import pytest
import torch

import ttnn

pytestmark = pytest.mark.use_module_device


@pytest.mark.parametrize("cur_pos", [127, 4000, 30000])
@pytest.mark.parametrize("nh, nkv, d, block_size", [(32, 8, 128, 32), (32, 8, 128, 64)])
def test_split_kv_reads_bit_identical(device, cur_pos, nh, nkv, d, block_size):
    torch.manual_seed(0)
    b, max_seq = 1, 32768
    num_blocks = max_seq // block_size
    k = torch.randn(num_blocks, nkv, block_size, d)
    v = torch.randn(num_blocks, nkv, block_size, d)
    page_table = torch.randperm(num_blocks, dtype=torch.int32).reshape(b, num_blocks)
    q = torch.randn(1, b, nh, d)

    dram = ttnn.DRAM_MEMORY_CONFIG
    tt_k = ttnn.as_tensor(k, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)
    tt_v = ttnn.as_tensor(v, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)
    tt_q = ttnn.as_tensor(q, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)
    tt_pt = ttnn.Tensor(page_table, ttnn.int32).to(device)
    tt_pos = ttnn.Tensor(torch.tensor([cur_pos] * b), ttnn.int32).to(device)
    compute = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )

    def run(split):
        cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(8, 8),
            q_chunk_size=0,
            k_chunk_size=0,
            exp_approx_mode=False,
            split_kv_reads=split,
        )
        out = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            tt_q,
            tt_k,
            tt_v,
            tt_pt,
            cur_pos_tensor=tt_pos,
            scale=d**-0.5,
            program_config=cfg,
            compute_kernel_config=compute,
            memory_config=dram,
        )
        return ttnn.to_torch(out)[:, :, :nh, :]

    base, split = run(False), run(True)
    assert torch.equal(base, split), f"max abs diff {(base.float() - split.float()).abs().max().item()}"
    assert base.abs().sum() > 0
