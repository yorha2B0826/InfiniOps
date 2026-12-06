import itertools

import ninetoothed
import ninetoothed.language as ntl
import ntops

_BLOCK_SIZES = (256, 512)

_DTYPES = ("float32", "float16", "bfloat16")

_DEFAULT_NDIMS = (2, 3, 4)

_CONFIGS = tuple(
    (
        (),
        {
            "ndim": ndim,
            "num_normalized_dims": 1,
            "input_dtype": dtype,
            "weight_dtype": dtype,
            "output_dtype": dtype,
            "block_size": block_size,
        },
        {},
    )
    for ndim, dtype, block_size in itertools.product(
        _DEFAULT_NDIMS,
        (getattr(ninetoothed, name) for name in _DTYPES),
        _BLOCK_SIZES,
    )
)

_FAST_SMALL_CONFIGS = tuple(
    (
        (),
        {
            "dtype": getattr(ninetoothed, name),
            "block_size": 256,
        },
        {"num_stages": 1, "num_warps": 2},
    )
    for name in _DTYPES
)

_FAST_LARGE_CONFIGS = tuple(
    (
        (),
        {
            "dtype": getattr(ninetoothed, name),
            "block_size": 8192,
        },
        {"num_stages": 1, "num_warps": 8},
    )
    for name in _DTYPES
)


def premake_single_pass(dtype=None, block_size=256):
    """Single-pass register-resident RmsNorm for 2D [M, N] with N <= block_size."""
    def arrangement(input, weight, eps, output, num_normalized_elements):
        def t2(x):
            a = x.tile((1, block_size)).squeeze((1,))
            a.dtype = a.dtype.squeeze((0,))
            return a

        return (
            t2(input),
            t2(weight),
            eps,
            t2(output),
            num_normalized_elements,
        )

    def application(input, weight, eps, output, num_normalized_elements):
        eps_f32 = ntl.cast(eps, ntl.float32)
        n_elem = ntl.cast(num_normalized_elements, ntl.float32)
        x_f32 = ntl.cast(input, ntl.float32)
        scale = ntl.rsqrt(ntl.sum(x_f32 * x_f32) / n_elem + eps_f32)
        w_f32 = ntl.cast(weight, ntl.float32)
        output = ntl.cast(x_f32 * scale * w_f32, output.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            ninetoothed.Tensor(2, other=0, dtype=dtype),
            ninetoothed.Tensor(2, other=0, dtype=dtype),
            ninetoothed.Tensor(0, dtype=ninetoothed.float64),
            ninetoothed.Tensor(2, other=0, dtype=dtype),
            ninetoothed.Tensor(0, dtype=ninetoothed.int64),
        ),
    )


def build(output_dir):
    variant_dir = output_dir / "rms_norm"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        ntops.kernels.rms_norm.premake,
        _CONFIGS,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_rms_norm",
        output_dir=variant_dir,
        lazy=False,
    )
    ninetoothed.build(
        premake_single_pass,
        _FAST_SMALL_CONFIGS,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_rms_norm_fast_256",
        output_dir=variant_dir,
        lazy=False,
    )
    ninetoothed.build(
        premake_single_pass,
        _FAST_LARGE_CONFIGS,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_rms_norm_fast_8192",
        output_dir=variant_dir,
        lazy=False,
    )
