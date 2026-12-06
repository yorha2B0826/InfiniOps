import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

_DATA_DTYPES = (ninetoothed.bfloat16, ninetoothed.float16, ninetoothed.float32)
_BLOCK_SIZE = 512


def premake_silu_and_mul(dtype=None, block_size=_BLOCK_SIZE):
    """Fused SiluAndMul on 2D [M, H]: out = silu(gate) * up."""
    def arrangement(gate, up, out):
        def t2(x):
            a = x.tile((1, block_size))
            a.dtype = a.dtype.squeeze((0,))
            return a
        return t2(gate), t2(up), t2(out)

    def application(gate, up, out):
        g = ntl.cast(gate, ntl.float32)
        u = ntl.cast(up, ntl.float32)
        sig = 1.0 / (1.0 + ntl.exp(-g))
        out = ntl.cast((g * sig) * u, out.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(2, other=0, dtype=dtype),
            Tensor(2, other=0, dtype=dtype),
            Tensor(2, other=0, dtype=dtype),
        ),
    )


def build(output_dir):
    variant_dir = output_dir / "silu_and_mul"
    variant_dir.mkdir(parents=True, exist_ok=True)
    cfgs = tuple(
        ((), {"dtype": dt}, {"num_stages": 1, "num_warps": 4})
        for dt in _DATA_DTYPES
    )
    ninetoothed.build(
        premake_silu_and_mul,
        cfgs,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_silu_and_mul",
        output_dir=variant_dir,
        lazy=False,
    )
