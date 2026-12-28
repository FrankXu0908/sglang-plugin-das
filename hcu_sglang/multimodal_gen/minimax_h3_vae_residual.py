import triton
import triton.language as tl


@triton.jit
def _scaled_residual_add(out, residual, x, scale, count, width, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    values = tl.load(x + offsets, mask=mask, other=0).to(tl.float32)
    scales = tl.load(scale + offsets % width, mask=mask, other=0)
    product = tl.inline_asm_elementwise(
        asm="v_mul_f32 $0, $1, $2",
        constraints="=v,v,v",
        args=[values, scales],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    base = tl.load(residual + offsets, mask=mask, other=0)
    tl.store(out + offsets, base + product, mask=mask)
