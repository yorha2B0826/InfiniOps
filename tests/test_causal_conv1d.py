import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("target_slot", (0, 1))
@pytest.mark.parametrize("index_dtype", (torch.int32, torch.int64))
def test_bf16_causal_conv1d_packed_tail_and_indexed_state(device, target_slot, index_dtype):
    if not hasattr(infini.ops, "causal_conv1d") or device != "cuda":
        pytest.skip("requires a CUDA-like CausalConv1d provider")

    # Nonzero packed offset, partial last tile and partial channel block.
    tokens, channels = 271, 65
    begin, end = 5, 264
    dtype = torch.bfloat16
    qkv = torch.randn((1, tokens, channels), dtype=dtype, device=device)
    weight = torch.randn((channels, 1, 4), dtype=dtype, device=device)
    initial = torch.randn((3, channels, 3), dtype=dtype, device=device)
    state = initial.clone()
    out = torch.full_like(qkv, -77)
    cu = torch.tensor((begin, end), dtype=index_dtype, device=device)
    source = torch.tensor((0,), dtype=index_dtype, device=device)
    target = torch.tensor((target_slot,), dtype=index_dtype, device=device)

    infini.ops.causal_conv1d(
        qkv, weight, state, None, cu, source, target,
        out=out, stream=get_stream(device),
    )

    history = torch.cat((initial[0:1].transpose(1, 2), qkv[:, begin:end]), dim=1)
    windows = history.unfold(1, 4, 1).float()
    expected = (windows * weight[:, 0].float()).sum(-1).to(dtype)
    torch.testing.assert_close(out[:, begin:end], expected, rtol=8e-3, atol=2e-3)
    assert torch.all(out[:, :begin] == -77)
    assert torch.all(out[:, end:] == -77)
    for slot in range(3):
        expected_state = history[0, -3:].T if slot == target_slot else initial[slot]
        torch.testing.assert_close(state[slot], expected_state, rtol=0, atol=0)
