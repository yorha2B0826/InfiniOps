import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

_DATA_DTYPES = (ninetoothed.bfloat16, ninetoothed.float16, ninetoothed.float32)
_BLOCK_H = 64


def premake_gating(dtype=None, block_h=_BLOCK_H):
    """FusedGatedDeltaNetGating on 2D [M, H] (broadcasting A_log, dt_bias along M)."""
    def arrangement(A_log, a, b, dt_bias, beta_val, thresh_val, g_out, beta_out):
        def t2(x):
            t = x.tile((1, block_h))
            t.dtype = t.dtype.squeeze((0,))
            return t
        return (
            t2(A_log),
            t2(a),
            t2(b),
            t2(dt_bias),
            beta_val,
            thresh_val,
            t2(g_out),
            t2(beta_out),
        )

    def application(A_log, a, b, dt_bias, beta_val, thresh_val, g_out, beta_out):
        af = ntl.cast(a, ntl.float32)
        bf = ntl.cast(b, ntl.float32)
        al = ntl.cast(A_log, ntl.float32)
        db = ntl.cast(dt_bias, ntl.float32)
        bt = ntl.cast(beta_val, ntl.float32)
        th = ntl.cast(thresh_val, ntl.float32)

        x = af + db
        bx = bt * x
        safe_bx = ntl.where(bx <= th, bx, 0.0)
        softplus = ntl.where(bx <= th, ntl.log(1.0 + ntl.exp(safe_bx)) / bt, x)
        g_out = -ntl.exp(al) * softplus  # noqa: F841

        z = ntl.exp(ntl.where(bf >= 0.0, -bf, bf))
        beta_out = ntl.where(bf >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(2, other=0, dtype=dtype),
            Tensor(2, other=0, dtype=dtype),
            Tensor(2, other=0, dtype=dtype),
            Tensor(2, other=0, dtype=dtype),
            Tensor(0, dtype=ninetoothed.float32),
            Tensor(0, dtype=ninetoothed.float32),
            Tensor(2, other=0, dtype=ninetoothed.float32),
            Tensor(2, other=0, dtype=ninetoothed.float32),
        ),
    )


def build(output_dir):
    variant_dir = output_dir / "fused_gated_delta_net_gating"
    variant_dir.mkdir(parents=True, exist_ok=True)
    cfgs = tuple(
        ((), {"dtype": dt}, {"num_stages": 1, "num_warps": 1})
        for dt in _DATA_DTYPES
    )
    ninetoothed.build(
        premake_gating,
        cfgs,
        meta_parameters=("block_h",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_fused_gdn_gating",
        output_dir=variant_dir,
        lazy=False,
    )
