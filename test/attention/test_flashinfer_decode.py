# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import pytest
import torch

from litgpt.utils import _RunIf

from keys_values.attention import flashinfer_ops


@_RunIf(min_cuda_gpus=1)
@pytest.mark.skipif(
    not flashinfer_ops.is_available(),
    reason="Vendored FlashInfer kernels are not built",
)
@pytest.mark.parametrize("batch_size", [1, 8])
@pytest.mark.parametrize("group_size", [2, 4])
@pytest.mark.parametrize("kv_len", [1, 255, 257, 4096, 33000])
def test_dense_decode_matches_pytorch_sdpa(batch_size, group_size, kv_len):
    """
    Dense single-token decode (`return_weights=False`) against PyTorch SDPA.
    The query is the last position, so it attends to every key.
    """
    seed = 31415927 + kv_len + 7 * group_size + 13 * batch_size
    torch.random.manual_seed(seed)
    device = torch.device("cuda", 0)
    dtype = torch.bfloat16
    n_query_groups = 4
    n_head = n_query_groups * group_size
    head_size = 128
    scale = 1.0 / head_size**0.5
    query = torch.randn(batch_size, n_head, head_size, device=device, dtype=dtype)
    key = torch.randn(
        batch_size, kv_len, n_query_groups, head_size, device=device, dtype=dtype
    )
    value = torch.randn_like(key)

    output, weights = flashinfer_ops.sdpa_decode(
        query, key, value, scale, return_weights=False
    )
    assert weights is None
    assert output.shape == query.shape
    assert output.dtype == dtype

    # Reference in float32 from the same bf16 inputs.
    # (B, n_head, 1, hs), (B, n_query_groups, kv_len, hs)
    ref = torch.nn.functional.scaled_dot_product_attention(
        query.float().unsqueeze(2),
        key.float().transpose(1, 2),
        value.float().transpose(1, 2),
        scale=scale,
        enable_gqa=True,
    ).squeeze(2)
    output = output.float()
    torch.testing.assert_close(output, ref, atol=1e-2, rtol=2e-2)
    # Outputs shrink like 1/sqrt(kv_len), so also check the relative error
    rel_err = (output - ref).norm() / ref.norm()
    assert rel_err < 1e-2, f"relative error {rel_err:.2e}"
