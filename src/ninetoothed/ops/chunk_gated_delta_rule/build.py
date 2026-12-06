import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

_DATA_DTYPES = (ninetoothed.bfloat16, ninetoothed.float16, ninetoothed.float32)
_C = 32
_H = 16
_D = 128
_BV = 32


def premake_chunk_cumsum(C=_C):
    """[Hv, T_pad] -> g_cum [Hv, T_pad] (zero-padded via other=0 on input g)."""
    def arrangement(g, g_cum):
        def t2(x):
            a = x.tile((1, C))
            a.dtype = a.dtype.squeeze((0,))
            return a
        return t2(g), t2(g_cum)

    def application(g, g_cum):
        gf = ntl.cast(g, ntl.float32)
        r = g.offsets(-1) % g.shape[0]
        incl = r[:, None] >= r[None, :]
        g_cum = ntl.sum(ntl.where(incl, gf[None, :], 0.0), axis=1)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(2, other=0, dtype=ninetoothed.float32),
            Tensor(2, other=0, dtype=ninetoothed.float32),
        ),
    )


def premake_l2norm_tiled(dtype=None, B=32, D=_D):
    """Tiled 3D row L2-norm on [Hk, T, D] -> [Hk, T, D] (no GQA duplication!)."""
    def arrangement(x, scale, use_l2norm, out):
        def t3(t):
            a = t.tile((1, B, D)).squeeze((2,))
            a.dtype = a.dtype.squeeze((0,))
            return a
        return t3(x), scale, use_l2norm, t3(out)

    def application(x, scale, use_l2norm, out):
        xf = ntl.cast(x, ntl.float32)
        sc = ntl.cast(scale, ntl.float32)
        if use_l2norm:
            inv = ntl.rsqrt(ntl.sum(xf * xf, axis=1) + 1e-6) * sc
            xf = xf * inv[:, None]
        else:
            xf = xf * sc
        out = ntl.cast(xf, out.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(3, other=0, dtype=dtype),
            Tensor(0, dtype=ninetoothed.float32),
            Tensor(0, dtype=ninetoothed.int32),
            Tensor(3, other=0, dtype=dtype),
        ),
    )


def premake_inv16(dtype=None, H=_H, D=_D):
    """Exact 16x16 diagonal block forward-sub L_inv = (I + A_diag)^(-1) on [Hk, grp, nc, 16, D]."""
    def arrangement(k_n, g_cum, beta, m_diag):
        kn = k_n.tile((1, 1, 1, H, D)).squeeze((3, 4))
        kn.dtype = kn.dtype.squeeze((0, 1, 2))

        def t4(x):
            a = x.tile((1, 1, 1, H)).squeeze((3,))
            a.dtype = a.dtype.squeeze((0, 1, 2))
            return a

        mo = m_diag.tile((1, 1, 1, H, H)).squeeze((3, 4))
        mo.dtype = mo.dtype.squeeze((0, 1, 2))
        return kn, t4(g_cum), t4(beta), mo

    def application(k_n, g_cum, beta, m_diag):
        r = k_n.offsets(-2) % k_n.shape[0]
        strict = r[:, None] > r[None, :]
        kk = ntl.zeros((k_n.shape[0], k_n.shape[0]), dtype=ntl.float32)
        for _ in range(1):
            kk += ntl.dot(k_n, ntl.trans(k_n))
        diff = g_cum[:, None] - g_cum[None, :]
        decay = ntl.where(strict, ntl.exp(ntl.where(strict, diff, 0.0)), 0.0)
        At = ntl.trans(beta[:, None] * decay * kk)

        Mt = ntl.zeros((k_n.shape[0], k_n.shape[0]), dtype=ntl.float32)
        for i in range(1, k_n.shape[0]):
            col_a = ntl.sum(ntl.where(r[None, :] == i, At, 0.0), axis=1)
            upd = -col_a - ntl.sum(Mt * col_a[None, :], axis=1)
            Mt = ntl.where(r[None, :] == i, upd[:, None], Mt)
        m_val = ntl.trans(Mt) + ntl.where(r[:, None] == r[None, :], 1.0, 0.0)
        m_diag = ntl.cast(m_val, m_diag.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(5, other=0, dtype=dtype),
            Tensor(4, other=0, dtype=ninetoothed.float32),
            Tensor(4, other=0, dtype=ninetoothed.float32),
            Tensor(5, other=0, dtype=dtype),
        ),
    )


def premake_merge16(dtype=None, H=_H, D=_D):
    """Exact 32x32 off-diagonal block merge: M10 = -L11_inv @ A10 @ L00_inv."""
    def arrangement(k0, k1, g0, g1, b1, l00, l11, m10):
        def tk(x):
            a = x.tile((1, 1, 1, H, D)).squeeze((3, 4))
            a.dtype = a.dtype.squeeze((0, 1, 2))
            return a

        def tg(x):
            a = x.tile((1, 1, 1, H)).squeeze((3,))
            a.dtype = a.dtype.squeeze((0, 1, 2))
            return a

        def tm(x):
            a = x.tile((1, 1, 1, H, H)).squeeze((3, 4))
            a.dtype = a.dtype.squeeze((0, 1, 2))
            return a

        return tk(k0), tk(k1), tg(g0), tg(g1), tg(b1), tm(l00), tm(l11), tm(m10)

    def application(k0, k1, g0, g1, b1, l00, l11, m10):
        kk = ntl.zeros(m10.shape, dtype=ntl.float32)
        for _ in range(1):
            kk += ntl.dot(k1, ntl.trans(k0))
        a10 = ntl.cast(b1[:, None] * ntl.exp(g1[:, None] - g0[None, :]) * kk, l00.dtype)
        tmp = ntl.zeros(m10.shape, dtype=ntl.float32)
        for _ in range(1):
            tmp += ntl.dot(a10, l00)
        res = ntl.zeros(m10.shape, dtype=ntl.float32)
        for _ in range(1):
            res += ntl.dot(l11, ntl.cast(tmp, l11.dtype))
        m10 = ntl.cast(-res, m10.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(5, other=0, dtype=dtype),
            Tensor(5, other=0, dtype=dtype),
            Tensor(4, other=0, dtype=ninetoothed.float32),
            Tensor(4, other=0, dtype=ninetoothed.float32),
            Tensor(4, other=0, dtype=ninetoothed.float32),
            Tensor(5, other=0, dtype=dtype),
            Tensor(5, other=0, dtype=dtype),
            Tensor(5, other=0, dtype=dtype),
        ),
    )


def premake_compute_w(dtype=None, C=_C, D=_D):
    """W = M @ (beta * exp(G) * K), zero-copy GQA on k_n [Hk, grp, T_pad, D]."""
    def arrangement(m_in, k_n, g_cum, beta, w_out):
        mi = m_in.tile((1, 1, 1, C, C)).squeeze((3, 4))
        mi.dtype = mi.dtype.squeeze((0, 1, 2))

        def t4(x):
            a = x.tile((1, 1, C, D)).squeeze((3,))
            a.dtype = a.dtype.squeeze((0, 1))
            return a

        def t3(x):
            a = x.tile((1, 1, C))
            a.dtype = a.dtype.squeeze((0, 1))
            return a

        return mi, t4(k_n), t3(g_cum), t3(beta), t4(w_out)

    def application(m_in, k_n, g_cum, beta, w_out):
        acc = ntl.zeros(w_out.shape, dtype=ntl.float32)
        rhs = ntl.cast((beta * ntl.exp(g_cum))[:, None] * ntl.cast(k_n, ntl.float32), m_in.dtype)
        for _ in range(1):
            acc += ntl.dot(m_in, rhs)
        w_out = ntl.cast(acc, w_out.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(5, other=0, dtype=dtype),
            Tensor(4, other=0, dtype=dtype),
            Tensor(3, other=0, dtype=ninetoothed.float32),
            Tensor(3, other=0, dtype=ninetoothed.float32),
            Tensor(4, other=0, dtype=dtype),
        ),
    )


def premake_compute_u(dtype=None, C=_C, D=_D):
    """U = M @ (beta * V)."""
    def arrangement(m_in, v, beta, u_out):
        mi = m_in.tile((1, 1, C, C)).squeeze((2, 3))
        mi.dtype = mi.dtype.squeeze((0, 1))

        def t3(x):
            a = x.tile((1, C, D)).squeeze((2,))
            a.dtype = a.dtype.squeeze((0,))
            return a

        def t2(x):
            a = x.tile((1, C))
            a.dtype = a.dtype.squeeze((0,))
            return a

        return mi, t3(v), t2(beta), t3(u_out)

    def application(m_in, v, beta, u_out):
        acc = ntl.zeros(u_out.shape, dtype=ntl.float32)
        rhs = ntl.cast(beta[:, None] * ntl.cast(v, ntl.float32), m_in.dtype)
        for _ in range(1):
            acc += ntl.dot(m_in, rhs)
        u_out = ntl.cast(acc, u_out.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(4, other=0, dtype=dtype),
            Tensor(3, other=0, dtype=dtype),
            Tensor(2, other=0, dtype=ninetoothed.float32),
            Tensor(3, other=0, dtype=dtype),
        ),
    )


def premake_compute_p(dtype=None, C=_C, D=_D):
    """P = tril_incl((Q @ K^T) * exp(G_i - G_j)), zero-copy GQA on q_n, k_n."""
    def arrangement(q_n, k_n, g_cum, p_out):
        def t4(x):
            a = x.tile((1, 1, C, D)).squeeze((3,))
            a.dtype = a.dtype.squeeze((0, 1))
            return a

        gc = g_cum.tile((1, 1, C))
        gc.dtype = gc.dtype.squeeze((0, 1))

        po = p_out.tile((1, 1, 1, C, C)).squeeze((3, 4))
        po.dtype = po.dtype.squeeze((0, 1, 2))
        return t4(q_n), t4(k_n), gc, po

    def application(q_n, k_n, g_cum, p_out):
        r = q_n.offsets(-2) % q_n.shape[0]
        incl = r[:, None] >= r[None, :]
        qk = ntl.zeros(p_out.shape, dtype=ntl.float32)
        for _ in range(1):
            qk += ntl.dot(q_n, ntl.trans(k_n))
        diff = g_cum[:, None] - g_cum[None, :]
        p_val = ntl.where(incl, qk * ntl.exp(ntl.where(incl, diff, 0.0)), 0.0)
        p_out = ntl.cast(p_val, p_out.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(4, other=0, dtype=dtype),
            Tensor(4, other=0, dtype=dtype),
            Tensor(3, other=0, dtype=ninetoothed.float32),
            Tensor(5, other=0, dtype=dtype),
        ),
    )


def premake_scale_q(dtype=None, C=_C, D=_D):
    """q_g[hk, grp, t, d] = q_n[hk, grp, t, d] * exp(g_cum[hk, grp, t])."""
    def arrangement(q_n, g_cum, q_g):
        def t4(x):
            a = x.tile((1, 1, C, D)).squeeze((3,))
            a.dtype = a.dtype.squeeze((0, 1))
            return a

        g = g_cum.tile((1, 1, C))
        g.dtype = g.dtype.squeeze((0, 1))
        return t4(q_n), g, t4(q_g)

    def application(q_n, g_cum, q_g):
        q_g = ntl.cast(ntl.cast(q_n, ntl.float32) * ntl.exp(g_cum)[:, None], q_g.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(4, other=0, dtype=dtype),
            Tensor(3, other=0, dtype=ninetoothed.float32),
            Tensor(4, other=0, dtype=dtype),
        ),
    )


def premake_scale_k_t(dtype=None, C=_C, D=_D):
    """k_dec_t[hk, grp, c, d, t] = k_n[hk, grp, c*C+t, d] * exp(g_last[hk, grp, c] - g_cum[hk, grp, c*C+t])."""
    def arrangement(k_n, g_cum, g_last, k_dec_t):
        kn = k_n.tile((1, 1, C, D)).squeeze((3,))
        kn.dtype = kn.dtype.squeeze((0, 1))

        gc = g_cum.tile((1, 1, C))
        gc.dtype = gc.dtype.squeeze((0, 1))

        gl = g_last.tile((1, 1, 1))
        gl.dtype = gl.dtype.squeeze((0, 1, 2))

        kt = k_dec_t.permute((0, 1, 2, 4, 3)).tile((1, 1, 1, C, D)).squeeze((3, 4))
        kt.dtype = kt.dtype.squeeze((0, 1, 2))
        return kn, gc, gl, kt

    def application(k_n, g_cum, g_last, k_dec_t):
        k_dec_t = ntl.cast(
            ntl.cast(k_n, ntl.float32) * ntl.exp(g_last - g_cum)[:, None],
            k_dec_t.dtype,
        )  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(4, other=0, dtype=dtype),
            Tensor(3, other=0, dtype=ninetoothed.float32),
            Tensor(3, other=0, dtype=ninetoothed.float32),
            Tensor(5, other=0, dtype=dtype),
        ),
    )


def premake_pad_2d(C=_C):
    """[Hv, length] -> [Hv, T_pad] fp32 contiguous, zero-padded via other=0."""
    def arrangement(src, dst):
        def t2(x):
            a = x.tile((1, C))
            a.dtype = a.dtype.squeeze((0,))
            return a
        return t2(src), t2(dst)

    def application(src, dst):
        dst = ntl.cast(src, ntl.float32)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(2, other=0, dtype=ninetoothed.float32),
            Tensor(2, other=0, dtype=ninetoothed.float32),
        ),
    )


def premake_exp_2d():
    """exp_gl[h, c] = exp(g_last[h, c])."""
    def arrangement(x, y):
        return x.tile((1, 32)), y.tile((1, 32))

    def application(x, y):
        y = ntl.exp(x)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(2, other=0, dtype=ninetoothed.float32),
            Tensor(2, other=0, dtype=ninetoothed.float32),
        ),
    )


def premake_state_to_fp32_t(dtype=None):
    """dst[h, dk, dv] = fp32(src[h, dv, dk])."""
    def arrangement(src, dst):
        s = src.tile((1, 32, 32))
        s.dtype = s.dtype.squeeze((0,))
        d = dst.permute((0, 2, 1)).tile((1, 32, 32))
        d.dtype = d.dtype.squeeze((0,))
        return s, d

    def application(src, dst):
        dst = ntl.cast(src, ntl.float32)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(3, other=0, dtype=dtype),
            Tensor(3, other=0, dtype=ninetoothed.float32),
        ),
    )


def premake_state_from_fp32_t(dtype=None):
    """dst[h, dv, dk] = dtype(src[h, dk, dv])."""
    def arrangement(src, dst):
        s = src.tile((1, 32, 32))
        s.dtype = s.dtype.squeeze((0,))
        d = dst.permute((0, 2, 1)).tile((1, 32, 32))
        d.dtype = d.dtype.squeeze((0,))
        return s, d

    def application(src, dst):
        dst = ntl.cast(src, dst.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(3, other=0, dtype=ninetoothed.float32),
            Tensor(3, other=0, dtype=dtype),
        ),
    )


def premake_state_pass(dtype=None, C=_C, D=_D, Bv=_BV):
    """FLA Stage A: per-(head, Dv-tile) sequential state recurrence (H in FP32 regs, Tensor Core dot)."""
    def arrangement(k_dec_t, w_in, u_in, exp_gl, init_h, h_hist, final_h):
        def t_h(s):
            a = s.tile((1, D, Bv)).squeeze((1,))
            a.dtype = a.dtype.squeeze((0,))
            return a

        hi = t_h(init_h)
        hf = t_h(final_h)
        num_dv_tiles = hi.shape[1]

        def t_seq_d(x):
            a = x.tile((1, C, D)).tile((1, -1, 1)).expand((-1, num_dv_tiles, -1))
            a = a.squeeze((2,))
            a.dtype = a.dtype.squeeze((0, 2))
            a.dtype.dtype = a.dtype.dtype.squeeze((0,))
            return a

        def t_seq_kt(x):
            a = x.tile((1, 1, D, C)).squeeze((2, 3)).tile((1, -1)).expand((-1, num_dv_tiles))
            a.dtype = a.dtype.squeeze((0,))
            a.dtype.dtype = a.dtype.dtype.squeeze((0, 1))
            return a

        def t_seq_v(x):
            a = x.tile((1, C, Bv)).permute((0, 2, 1)).tile((1, 1, -1))
            a = a.squeeze((2,))
            a.dtype = a.dtype.squeeze((0, 1))
            a.dtype.dtype = a.dtype.dtype.squeeze((0,))
            return a

        def t_h_hist(x):
            a = x.tile((1, 1, D, Bv)).squeeze((2,)).permute((0, 2, 1)).tile((1, 1, -1)).squeeze((2,))
            a.dtype = a.dtype.squeeze((0, 1))
            a.dtype.dtype = a.dtype.dtype.squeeze((0, 1))
            return a

        egl = exp_gl.tile((1, 1)).tile((1, -1)).expand((-1, num_dv_tiles))
        egl.dtype = egl.dtype.squeeze((0,))
        egl.dtype.dtype = egl.dtype.dtype.squeeze((0, 1))

        return (
            t_seq_kt(k_dec_t),
            t_seq_d(w_in),
            t_seq_v(u_in),
            egl,
            hi,
            t_h_hist(h_hist),
            hf,
        )

    def application(k_dec_t, w_in, u_in, exp_gl, init_h, h_hist, final_h):
        H = init_h
        num_chunks = w_in.shape[0]
        for c in range(num_chunks):
            h_cast = ntl.cast(H, h_hist[c].dtype)
            h_hist[c] = h_cast
            u_new = ntl.cast(u_in[c], ntl.float32) - ntl.dot(w_in[c], h_cast)
            H = exp_gl[c] * H + ntl.dot(k_dec_t[c], ntl.cast(u_new, k_dec_t[c].dtype))
        final_h = H  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(4, other=0, dtype=dtype),
            Tensor(3, other=0, dtype=dtype),
            Tensor(3, other=0, dtype=dtype),
            Tensor(2, other=0, dtype=ninetoothed.float32),
            Tensor(3, other=0, dtype=ninetoothed.float32),
            Tensor(4, other=0, dtype=dtype),
            Tensor(3, other=0, dtype=ninetoothed.float32),
        ),
    )


def premake_output_pass(dtype=None, C=_C, D=_D, Bv=_BV):
    """FLA Stage B: 100% parallel across (Hv, num_chunks, Dv//Bv), Tensor Core dot."""
    def arrangement(q_g, w_in, u_in, p_in, h_hist, out):
        o_t = out.tile((1, C, Bv))
        o_t.dtype = o_t.dtype.squeeze((0,))
        num_dv_tiles = o_t.shape[2]

        def t_seq_d(x):
            a = x.tile((1, C, D)).expand((-1, -1, num_dv_tiles))
            a.dtype = a.dtype.squeeze((0,))
            return a

        def t_seq_v(x):
            a = x.tile((1, C, Bv))
            a.dtype = a.dtype.squeeze((0,))
            return a

        def t_p(x):
            a = x.tile((1, 1, C, C)).squeeze((3,)).expand((-1, -1, num_dv_tiles))
            a.dtype = a.dtype.squeeze((0, 1))
            return a

        def t_h(x):
            a = x.tile((1, 1, D, Bv)).squeeze((2,))
            a.dtype = a.dtype.squeeze((0, 1))
            return a

        return t_seq_d(q_g), t_seq_d(w_in), t_seq_v(u_in), t_p(p_in), t_h(h_hist), o_t

    def application(q_g, w_in, u_in, p_in, h_hist, out):
        acc = ntl.zeros(out.shape, dtype=ntl.float32)
        for _ in range(1):
            u_new = ntl.cast(u_in, ntl.float32) - ntl.dot(w_in, h_hist)
            acc += ntl.dot(q_g, h_hist) + ntl.dot(p_in, ntl.cast(u_new, p_in.dtype))
        out = ntl.cast(acc, out.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            Tensor(3, other=0, dtype=dtype),
            Tensor(3, other=0, dtype=dtype),
            Tensor(3, other=0, dtype=dtype),
            Tensor(4, other=0, dtype=dtype),
            Tensor(4, other=0, dtype=dtype),
            Tensor(3, other=0, dtype=dtype),
        ),
    )


def build(output_dir):
    variant_dir = output_dir / "chunk_gated_delta_rule"
    variant_dir.mkdir(parents=True, exist_ok=True)

    def dt_cfgs(nw=4):
        return tuple(((), {"dtype": dt}, {"num_stages": 1, "num_warps": nw}) for dt in _DATA_DTYPES)

    fp32_nw1 = (((), {}, {"num_stages": 1, "num_warps": 1}),)

    specs = [
        ("infini_ops_ninetoothed_cgdr_cumsum", premake_chunk_cumsum, fp32_nw1),
        ("infini_ops_ninetoothed_cgdr_pad_2d", premake_pad_2d, fp32_nw1),
        ("infini_ops_ninetoothed_cgdr_l2norm", premake_l2norm_tiled, dt_cfgs(nw=2)),
        ("infini_ops_ninetoothed_cgdr_inv16", premake_inv16, dt_cfgs(nw=1)),
        ("infini_ops_ninetoothed_cgdr_merge16", premake_merge16, dt_cfgs(nw=2)),
        ("infini_ops_ninetoothed_cgdr_compute_w", premake_compute_w, dt_cfgs(nw=4)),
        ("infini_ops_ninetoothed_cgdr_compute_u", premake_compute_u, dt_cfgs(nw=4)),
        ("infini_ops_ninetoothed_cgdr_compute_p", premake_compute_p, dt_cfgs(nw=4)),
        ("infini_ops_ninetoothed_cgdr_scale_q", premake_scale_q, dt_cfgs(nw=4)),
        ("infini_ops_ninetoothed_cgdr_scale_k_t", premake_scale_k_t, dt_cfgs(nw=4)),
        ("infini_ops_ninetoothed_cgdr_exp_2d", premake_exp_2d, fp32_nw1),
        ("infini_ops_ninetoothed_cgdr_state_in", premake_state_to_fp32_t, dt_cfgs(nw=4)),
        ("infini_ops_ninetoothed_cgdr_state_out", premake_state_from_fp32_t, dt_cfgs(nw=4)),
        ("infini_ops_ninetoothed_cgdr_state_pass", premake_state_pass, dt_cfgs(nw=4)),
        ("infini_ops_ninetoothed_cgdr_output_pass", premake_output_pass, dt_cfgs(nw=4)),
    ]

    for kname, fn, cfgs in specs:
        ninetoothed.build(
            fn,
            cfgs,
            caller="cuda",
            kernel_name=kname,
            output_dir=variant_dir,
            lazy=False,
        )
