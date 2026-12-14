"""The products of a GPU in the interpreter of Triton (#513, speed round 3). The interpreter computes each tl.dot with
numpy: TF32 gives float32 products, and a float16 dot sums in float32 and rounds once at its end. emulate() makes the
interpreter round as the tensor cores do:

- TF32 ("truncate" or "nearest"): each input keeps the 10 high bits of its mantissa. "truncate" drops the 13 low bits,
  "nearest" rounds them (cvt.rna.tf32.f32). The products then sum in float32.
- A float16 dot (out_dtype float16): the sum goes to float16 after each step of ``chunk`` products. ``f16`` "nearest"
  or "zero" gives the rounding of each step. chunk 0 keeps the rounding of the interpreter.

calibrate_dots.py compares the errors of each mode with the GPU tables of round 2 (results/speed2/collapse/, an RTX
4090): TF32 "truncate" and a float16 step of 8 products to the nearest value give the GPU errors to 4 %. They are the
defaults.
"""
import numpy as np
from triton.runtime import interpreter

ORIGINAL = interpreter.InterpreterBuilder.create_dot


def tf32(x, mode):
    """float32 values with a mantissa of 10 bits."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    if mode == "nearest":
        bits = bits + np.uint32(0x1000)
    return (bits & np.uint32(0xFFFFE000)).view(np.float32)


def to_float16(x, mode):
    """float32 values to float16: to the nearest value, or toward 0."""
    out = x.astype(np.float16)
    if mode == "zero":
        bits = out.view(np.uint16).copy()
        bits[np.abs(out.astype(np.float32)) > np.abs(x)] -= np.uint16(1)
        out = bits.view(np.float16)
    return out


def float16_dot(a, b, acc, chunk, mode):
    """acc + a @ b for a [M, K] and b [K, N], with the float16 sum rounded after each step of ``chunk`` products."""
    (M, K), N = a.shape, b.shape[1]
    steps = -(-K // chunk)
    a = np.pad(a.astype(np.float32), ((0, 0), (0, steps * chunk - K))).reshape(M, steps, chunk).transpose(1, 0, 2)
    b = np.pad(b.astype(np.float32), ((0, steps * chunk - K), (0, 0))).reshape(steps, chunk, N)
    for part in np.matmul(a, b):      # [steps, M, N]: the sum of each step
        acc = to_float16(acc.astype(np.float32) + part, mode)
    return acc


def emulate(tf32_mode="truncate", chunk=8, f16="nearest"):
    """Replace the tl.dot of the interpreter (see the docstring of the module). emulate(None, 0) gives it back."""
    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        x, y, acc = a.data, b.data, d.data
        if tf32_mode and input_precision.name == "TF32" and x.dtype == np.float32:
            return interpreter.TensorHandle(np.matmul(tf32(x, tf32_mode), tf32(y, tf32_mode)) + acc, d.dtype.scalar)
        if chunk and acc.dtype == np.float16:
            return interpreter.TensorHandle(float16_dot(x, y, acc, chunk, f16), d.dtype.scalar)
        return ORIGINAL(self, a, b, d, input_precision, max_num_imprecise_acc)
    interpreter.InterpreterBuilder.create_dot = create_dot
