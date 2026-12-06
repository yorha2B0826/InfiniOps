import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

_DATA_DTYPES = (ninetoothed.bfloat16, ninetoothed.float16, ninetoothed.float32)
_BLOCK_SIZE = 512


def premake_mul(dtype=None, block_size=_BLOCK_SIZE):
    """1D vectorized elementwise Mul: out = a * b."""
    def arrangement(a, b, out):
        return a.tile((block_size,)), b.tile((block_size,)), out.tile((block_size,))

    def application(a, b, out):
        out = ntl.cast(ntl.cast(a, ntl.float32) * ntl.cast(b, ntl.float32), out.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(1, other=0, dtype=dtype),
            Tensor(1, other=0, dtype=dtype),
            Tensor(1, other=0, dtype=dtype),
        ),
    )


def build(output_dir):
    variant_dir = output_dir / "mul"
    variant_dir.mkdir(parents=True, exist_ok=True)
    cfgs = tuple(
        ((), {"dtype": dt}, {"num_stages": 1, "num_warps": 4})
        for dt in _DATA_DTYPES
    )
    ninetoothed.build(
        premake_mul,
        cfgs,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_mul",
        output_dir=variant_dir,
        lazy=False,
    )
