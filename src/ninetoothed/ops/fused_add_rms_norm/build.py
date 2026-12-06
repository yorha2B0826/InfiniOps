import itertools

import ninetoothed
import ninetoothed.language as ntl
from ntops.kernels.reduction import arrangement as reduction_arrangement

_BLOCK_SIZE = 1024
_FAST_BLOCK_SIZE = 8192

_DTYPES = ("float32", "float16", "bfloat16")

_DEFAULT_NDIMS = (2, 3, 4)

_CONFIGS = tuple(
    (
        (),
        {
            "ndim": ndim,
            "dtype": dtype,
            "block_size": _BLOCK_SIZE,
        },
        {"num_stages": 1},
    )
    for ndim, dtype in itertools.product(
        _DEFAULT_NDIMS,
        (getattr(ninetoothed, name) for name in _DTYPES),
    )
)

_FAST_CONFIGS = tuple(
    (
        (),
        {
            "dtype": getattr(ninetoothed, name),
            "block_size": _FAST_BLOCK_SIZE,
        },
        {"num_stages": 1, "num_warps": 8},
    )
    for name in _DTYPES
)


def premake(ndim, dtype=None, block_size=None):
    if block_size is None:
        raise ValueError("FusedAddRmsNorm requires an explicit block size")

    def arrangement_(input, residual, weight, has_weight, eps, num_normalized_elements):
        input_arranged, residual_arranged, weight_arranged = reduction_arrangement(
            input, residual, weight, dim=-1, block_size=block_size
        )
        return (
            input_arranged,
            residual_arranged,
            weight_arranged,
            has_weight,
            eps,
            num_normalized_elements,
        )

    def application(input, residual, weight, has_weight, eps, num_normalized_elements):
        acc = ntl.zeros(input.dtype.shape, dtype=ntl.float32)
        eps_f32 = ntl.cast(eps, ntl.float32)
        has_w = ntl.cast(has_weight, ntl.float32)
        n_elem = ntl.cast(num_normalized_elements, ntl.float32)

        for i in range(input.shape[0]):
            summed = ntl.cast(input[i], ntl.float32) + ntl.cast(residual[i], ntl.float32)
            rounded = ntl.cast(summed, residual.dtype.dtype)
            residual[i] = rounded
            norm_i = ntl.cast(rounded, ntl.float32)
            acc += norm_i * norm_i

        scale = ntl.rsqrt(ntl.sum(acc) / n_elem + eps_f32)

        for i in range(input.shape[0]):
            norm_i = ntl.cast(residual[i], ntl.float32)
            w_mult = has_w * ntl.cast(weight[i], ntl.float32) + (1.0 - has_w)
            input[i] = ntl.cast(norm_i * scale * w_mult, input.dtype.dtype)

    return (
        arrangement_,
        application,
        (
            ninetoothed.Tensor(ndim, other=0, dtype=dtype),
            ninetoothed.Tensor(ndim, other=0, dtype=dtype),
            ninetoothed.Tensor(ndim, other=0, dtype=dtype),
            ninetoothed.Tensor(0, dtype=ninetoothed.int32),
            ninetoothed.Tensor(0, dtype=ninetoothed.float64),
            ninetoothed.Tensor(0, dtype=ninetoothed.int64),
        ),
    )


def premake_single_pass(dtype=None, block_size=_FAST_BLOCK_SIZE):
    """Single-pass register-resident FusedAddRmsNorm for 2D [M, N] with N <= block_size."""
    def arrangement(input, residual, weight, has_weight, eps, num_normalized_elements):
        def t2(x):
            a = x.tile((1, block_size)).squeeze((1,))
            a.dtype = a.dtype.squeeze((0,))
            return a

        return (
            t2(input),
            t2(residual),
            t2(weight),
            has_weight,
            eps,
            num_normalized_elements,
        )

    def application(input, residual, weight, has_weight, eps, num_normalized_elements):
        eps_f32 = ntl.cast(eps, ntl.float32)
        has_w = ntl.cast(has_weight, ntl.float32)
        n_elem = ntl.cast(num_normalized_elements, ntl.float32)
        summed = ntl.cast(input, ntl.float32) + ntl.cast(residual, ntl.float32)
        rounded = ntl.cast(summed, residual.dtype)
        residual = rounded  # noqa: F841
        norm_val = ntl.cast(rounded, ntl.float32)
        scale = ntl.rsqrt(ntl.sum(norm_val * norm_val) / n_elem + eps_f32)
        w_mult = has_w * ntl.cast(weight, ntl.float32) + (1.0 - has_w)
        input = ntl.cast(norm_val * scale * w_mult, input.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            ninetoothed.Tensor(2, other=0, dtype=dtype),
            ninetoothed.Tensor(2, other=0, dtype=dtype),
            ninetoothed.Tensor(2, other=0, dtype=dtype),
            ninetoothed.Tensor(0, dtype=ninetoothed.int32),
            ninetoothed.Tensor(0, dtype=ninetoothed.float64),
            ninetoothed.Tensor(0, dtype=ninetoothed.int64),
        ),
    )


def build(output_dir):
    variant_dir = output_dir / "fused_add_rms_norm"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_fused_add_rms_norm",
        output_dir=variant_dir,
        lazy=False,
    )
    ninetoothed.build(
        premake_single_pass,
        _FAST_CONFIGS,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_fused_add_rms_norm_fast",
        output_dir=variant_dir,
        lazy=False,
    )
