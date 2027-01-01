"""Optional ROCm layout conversion, imported only by the Stem Fission worker."""
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def _transpose(src, dst, rows: tl.constexpr, cols: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    j = tl.program_id(1) * block + tl.arange(0, block)
    tile = tl.load(src + i[:, None] * cols + j[None, :],
                   (i[:, None] < rows) & (j[None, :] < cols), 0.)
    tl.store(dst + j[:, None] * rows + i[None, :], tl.trans(tile),
             (j[:, None] < cols) & (i[None, :] < rows))


def install(model):
    # The decoder feeds NHWC activations to convolutions expecting NCHW.
    # A tiled copy saved 18% on Small medium on the RX 9070 XT.
    hooks = []

    def convert(module, inputs):
        x, = inputs
        if (x.ndim != 4 or x.shape[0] != 1 or x.shape[1] < 64 or not x.is_cuda
                or x.dtype != torch.bfloat16 or not x.is_contiguous(memory_format=torch.channels_last)):
            return
        cols = x.shape[1]
        rows = x.numel() // cols
        try:
            with torch.cuda.device(x.device):
                y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
                _transpose[(triton.cdiv(rows, 64), triton.cdiv(cols, 64))](
                    x, y, rows, cols, 64, num_warps=4)
            return (y,)
        except Exception as exc:
            # Triton can import successfully but lack a compiler for this GPU.
            for hook in hooks:
                hook.remove()
            print(f"Stem Fission using ordinary layout conversion: {exc}", file=sys.stderr)

    for head in model.separators.values():
        for module in head.modules():
            if isinstance(module, torch.nn.Conv2d):
                hooks.append(module.register_forward_pre_hook(convert))
