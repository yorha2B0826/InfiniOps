import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

_DTYPES = (ninetoothed.float32, ninetoothed.float16, ninetoothed.bfloat16)

_INTERIOR_BLOCK_T = 32
_INTERIOR_BLOCK_C = 64
_STEP_BLOCK_C = 256


def premake_interior(dtype=None, block_t=_INTERIOR_BLOCK_T, block_c=_INTERIOR_BLOCK_C):
    """Interior causal conv1d (K=4) for t in [3, T-1]."""

    def arrangement(x0, x1, x2, x3, w0, w1, w2, w3, bias, has_bias, out):
        tile_2d = (block_t, block_c)
        return (
            x0.tile(tile_2d),
            x1.tile(tile_2d),
            x2.tile(tile_2d),
            x3.tile(tile_2d),
            w0.tile(tile_2d),
            w1.tile(tile_2d),
            w2.tile(tile_2d),
            w3.tile(tile_2d),
            bias.tile(tile_2d),
            has_bias,
            out.tile(tile_2d),
        )

    def application(x0, x1, x2, x3, w0, w1, w2, w3, bias, has_bias, out):
        hb = ntl.cast(has_bias, ntl.float32)
        acc = (
            ntl.cast(w0, ntl.float32) * ntl.cast(x0, ntl.float32)
            + ntl.cast(w1, ntl.float32) * ntl.cast(x1, ntl.float32)
            + ntl.cast(w2, ntl.float32) * ntl.cast(x2, ntl.float32)
            + ntl.cast(w3, ntl.float32) * ntl.cast(x3, ntl.float32)
            + hb * ntl.cast(bias, ntl.float32)
        )
        out = ntl.cast(acc, out.dtype)  # noqa: F841

    tensors = (
        Tensor(2, other=0, dtype=dtype),
        Tensor(2, other=0, dtype=dtype),
        Tensor(2, other=0, dtype=dtype),
        Tensor(2, other=0, dtype=dtype),
        Tensor(2, other=0, dtype=dtype),
        Tensor(2, other=0, dtype=dtype),
        Tensor(2, other=0, dtype=dtype),
        Tensor(2, other=0, dtype=dtype),
        Tensor(2, other=0, dtype=dtype),
        Tensor(0, dtype=ninetoothed.int32),
        Tensor(2, other=0, dtype=dtype),
    )
    return arrangement, application, tensors


def premake_step(dtype=None, block_c=_STEP_BLOCK_C):
    """Fused 1-step causal conv1d (K=4) + safe in-place/out-of-place state shift."""

    def arrangement(
        s0, s1, s2, x, w0, w1, w2, w3, bias, has_bias, out, ns0, ns1, ns2
    ):
        t1 = (block_c,)
        return (
            s0.tile(t1),
            s1.tile(t1),
            s2.tile(t1),
            x.tile(t1),
            w0.tile(t1),
            w1.tile(t1),
            w2.tile(t1),
            w3.tile(t1),
            bias.tile(t1),
            has_bias,
            out.tile(t1),
            ns0.tile(t1),
            ns1.tile(t1),
            ns2.tile(t1),
        )

    def application(
        s0, s1, s2, x, w0, w1, w2, w3, bias, has_bias, out, ns0, ns1, ns2
    ):
        v0 = s0
        v1 = s1
        v2 = s2
        vx = x
        hb = ntl.cast(has_bias, ntl.float32)
        acc = (
            ntl.cast(w0, ntl.float32) * ntl.cast(v0, ntl.float32)
            + ntl.cast(w1, ntl.float32) * ntl.cast(v1, ntl.float32)
            + ntl.cast(w2, ntl.float32) * ntl.cast(v2, ntl.float32)
            + ntl.cast(w3, ntl.float32) * ntl.cast(vx, ntl.float32)
            + hb * ntl.cast(bias, ntl.float32)
        )
        out = ntl.cast(acc, out.dtype)  # noqa: F841
        ns0 = v1  # noqa: F841
        ns1 = v2  # noqa: F841
        ns2 = vx  # noqa: F841

    tensors = (
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(0, dtype=ninetoothed.int32),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
    )
    return arrangement, application, tensors


def premake_boundary(dtype=None, block_c=_STEP_BLOCK_C):
    """Fused 3-token boundary (t=0,1,2) + final state commit (T >= 4), in-place safe."""

    def arrangement(
        s0, s1, s2, x0, x1, x2, t0, t1, t2,
        w0, w1, w2, w3, bias, has_bias,
        o0, o1, o2, ns0, ns1, ns2,
    ):
        tile = (block_c,)
        return (
            s0.tile(tile),
            s1.tile(tile),
            s2.tile(tile),
            x0.tile(tile),
            x1.tile(tile),
            x2.tile(tile),
            t0.tile(tile),
            t1.tile(tile),
            t2.tile(tile),
            w0.tile(tile),
            w1.tile(tile),
            w2.tile(tile),
            w3.tile(tile),
            bias.tile(tile),
            has_bias,
            o0.tile(tile),
            o1.tile(tile),
            o2.tile(tile),
            ns0.tile(tile),
            ns1.tile(tile),
            ns2.tile(tile),
        )

    def application(
        s0, s1, s2, x0, x1, x2, t0, t1, t2,
        w0, w1, w2, w3, bias, has_bias,
        o0, o1, o2, ns0, ns1, ns2,
    ):
        # Load all state inputs before any state stores (safe when ns aliases s).
        vs0 = ntl.cast(s0, ntl.float32)
        vs1 = ntl.cast(s1, ntl.float32)
        vs2 = ntl.cast(s2, ntl.float32)
        vx0 = ntl.cast(x0, ntl.float32)
        vx1 = ntl.cast(x1, ntl.float32)
        vx2 = ntl.cast(x2, ntl.float32)
        vw0 = ntl.cast(w0, ntl.float32)
        vw1 = ntl.cast(w1, ntl.float32)
        vw2 = ntl.cast(w2, ntl.float32)
        vw3 = ntl.cast(w3, ntl.float32)
        vb = ntl.cast(has_bias, ntl.float32) * ntl.cast(bias, ntl.float32)

        o0 = ntl.cast(vw0 * vs0 + vw1 * vs1 + vw2 * vs2 + vw3 * vx0 + vb, o0.dtype)  # noqa: F841
        o1 = ntl.cast(vw0 * vs1 + vw1 * vs2 + vw2 * vx0 + vw3 * vx1 + vb, o1.dtype)  # noqa: F841
        o2 = ntl.cast(vw0 * vs2 + vw1 * vx0 + vw2 * vx1 + vw3 * vx2 + vb, o2.dtype)  # noqa: F841

        ns0 = t0  # noqa: F841
        ns1 = t1  # noqa: F841
        ns2 = t2  # noqa: F841

    tensors = (
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(0, dtype=ninetoothed.int32),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
    )
    return arrangement, application, tensors


def premake_step_indexed(dtype=None, idx_bits=64, block_c=_STEP_BLOCK_C):
    """Zero-sync Decode (T=1) kernel reading rslot/wslot directly on GPU."""
    idx_dtype = ninetoothed.int64 if idx_bits == 64 else ninetoothed.int32

    def arrangement(x, w, bias, has_bias, s_in, s_out, init_idx, final_idx, out):
        def t_1d(t):
            return t.tile((block_c,))

        def t_w(t):
            a = t.tile((block_c, 1))
            a.dtype = a.dtype.squeeze((1,))
            a = a.tile((1, 4))
            a.dtype = a.dtype.squeeze((0,))
            return a.squeeze((1,))

        def t_state(t):
            a = t.tile((1, block_c, 1))
            a.dtype = a.dtype.squeeze((0, 2))
            a = a.tile((-1, 1, 3))
            a.dtype = a.dtype.squeeze((1,))
            return a.squeeze((0, 2))

        xt = t_1d(x)
        bt = t_1d(bias)
        ot = t_1d(out)
        wt = t_w(w)
        sit = t_state(s_in)
        sot = t_state(s_out)
        nc = xt.shape[0]
        iidx = init_idx.tile((-1,)).expand((nc,))
        fidx = final_idx.tile((-1,)).expand((nc,))
        return xt, wt, bt, has_bias, sit, sot, iidx, fidx, ot

    def application(x, w, bias, has_bias, s_in, s_out, init_idx, final_idx, out):
        rslot = ntl.cast(init_idx[0], ntl.int64)
        wslot = ntl.cast(final_idx[0], ntl.int64)
        s0 = ntl.cast(s_in[rslot, 0], ntl.float32)
        s1 = ntl.cast(s_in[rslot, 1], ntl.float32)
        s2 = ntl.cast(s_in[rslot, 2], ntl.float32)
        x0 = ntl.cast(x, ntl.float32)
        vb = ntl.cast(has_bias, ntl.float32) * ntl.cast(bias, ntl.float32)
        acc = (
            s0 * ntl.cast(w[0], ntl.float32)
            + s1 * ntl.cast(w[1], ntl.float32)
            + s2 * ntl.cast(w[2], ntl.float32)
            + x0 * ntl.cast(w[3], ntl.float32)
            + vb
        )
        out = ntl.cast(acc, out.dtype)  # noqa: F841
        s_out[wslot, 0] = ntl.cast(s1, s_out.dtype.dtype)
        s_out[wslot, 1] = ntl.cast(s2, s_out.dtype.dtype)
        s_out[wslot, 2] = ntl.cast(x0, s_out.dtype.dtype)

    tensors = (
        Tensor(1, other=0, dtype=dtype),
        Tensor(2, other=0, dtype=dtype),
        Tensor(1, other=0, dtype=dtype),
        Tensor(0, dtype=ninetoothed.int32),
        Tensor(3, other=0, dtype=dtype),
        Tensor(3, other=0, dtype=dtype),
        Tensor(1, dtype=idx_dtype),
        Tensor(1, dtype=idx_dtype),
        Tensor(1, other=0, dtype=dtype),
    )
    return arrangement, application, tensors


def build(output_dir):
    variant_dir = output_dir / "causal_conv1d"
    variant_dir.mkdir(parents=True, exist_ok=True)

    interior_configs = tuple(
        ((), {"dtype": dt, "block_t": _INTERIOR_BLOCK_T, "block_c": _INTERIOR_BLOCK_C}, {})
        for dt in _DTYPES
    )
    ninetoothed.build(
        premake_interior,
        interior_configs,
        meta_parameters=("block_t", "block_c"),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_causal_conv1d_interior",
        output_dir=variant_dir,
        lazy=False,
    )

    step_configs = tuple(
        ((), {"dtype": dt, "block_c": _STEP_BLOCK_C}, {})
        for dt in _DTYPES
    )
    ninetoothed.build(
        premake_step,
        step_configs,
        meta_parameters=("block_c",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_causal_conv1d_step",
        output_dir=variant_dir,
        lazy=False,
    )

    ninetoothed.build(
        premake_boundary,
        step_configs,
        meta_parameters=("block_c",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_causal_conv1d_boundary",
        output_dir=variant_dir,
        lazy=False,
    )

    step_indexed_configs = tuple(
        (
            (),
            {"dtype": dt, "idx_bits": ib, "block_c": _STEP_BLOCK_C},
            {"num_stages": 1, "num_warps": 4},
        )
        for dt in _DTYPES
        for ib in (32, 64)
    )
    ninetoothed.build(
        premake_step_indexed,
        step_indexed_configs,
        meta_parameters=("block_c",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_causal_conv1d_step_indexed",
        output_dir=variant_dir,
        lazy=False,
    )
