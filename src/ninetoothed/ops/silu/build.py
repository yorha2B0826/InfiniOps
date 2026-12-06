import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

_DATA_DTYPES = (ninetoothed.bfloat16, ninetoothed.float16, ninetoothed.float32)
_BLOCK_SIZE = 512


def premake_silu(dtype=None, block_size=_BLOCK_SIZE):
    """1D vectorized SiLU: out = x / (1 + exp(-x))."""
    def arrangement(x, out):
        return x.tile((block_size,)), out.tile((block_size,))

    def application(x, out):
        xf = ntl.cast(x, ntl.float32)
        out = ntl.cast(xf / (1.0 + ntl.exp(-xf)), out.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(1, other=0, dtype=dtype),
            Tensor(1, other=0, dtype=dtype),
        ),
    )


def build(output_dir):
    variant_dir = output_dir / "silu"
    variant_dir.mkdir(parents=True, exist_ok=True)
    cfgs = tuple(
        ((), {"dtype": dt}, {"num_stages": 1, "num_warps": 4})
        for dt in _DATA_DTYPES
    )
    ninetoothed.build(
        premake_silu,
        cfgs,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_silu",
        output_dir=variant_dir,
        lazy=False,
    )
