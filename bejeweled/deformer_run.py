"""Meta's deformer-separate in a fraction of the memory, reporting its progress.

Run by the Python DeFormer is installed in, never imported by bejeweled, so it can use
nothing of bejeweled's and nothing but what DeFormer itself brings.

DeFormer puts every row of a window through each layer as one batch, 7,392 of them in
its last fusion layer. The attention scores of one bottleneck layer come to 39 GB in
full precision and the widest linear layer to 9.8 GB, which hung a 48 GB M4 Pro until
the watchdog panicked it. The rows never look at each other, so here they go through in
groups, which held under 6 GB there. On the CPU the result is within -134 dB.
"""
import os
import sys

# Python puts this file's folder first on its path, where bejeweled's own deformer.py
# would be imported in place of Meta's package
_HERE = os.path.dirname(os.path.realpath(__file__))
sys.path[:] = [p for p in sys.path if os.path.realpath(p or os.curdir) != _HERE]

import torch  # noqa: E402
from deformer import DeFormer  # noqa: E402
from deformer import cli, inference  # noqa: E402
from deformer.model import blocks, layers  # noqa: E402

# The most one group's attention scores or hidden layer may take
GROUP_BYTES = 1 << 30

# The share of the memory Apple's GPU is recommended to use that this may. Past it
# PyTorch raises an error, where its own limit is above what the machine has and lets
# it swap until nothing responds.
MPS_SHARE = 0.5


def _settled(x):
    """Wait for Apple's GPU. PyTorch queues its work and frees nothing the queue still
    uses, so groups run back to back held 19 GB for 6 GB of tensors, at the same speed."""
    if x.device.type == "mps":
        torch.mps.synchronize()
    return x


def _grouped(run, x, dim, row_bytes):
    """`run` over `x` in groups along `dim`, each within GROUP_BYTES."""
    rows = max(1, GROUP_BYTES // max(1, row_bytes))
    if rows >= x.shape[dim]:
        return _settled(run(x))
    out = None
    for start in range(0, x.shape[dim], rows):
        count = min(rows, x.shape[dim] - start)
        part = _settled(run(x.narrow(dim, start, count)))
        if out is None:
            # Made from the first result, whose type autocast may have changed
            out = part.new_empty(x.shape)
        out.narrow(dim, start, count).copy_(part)
    return out


def shrink():
    """Have the model's row-wise layers work in groups."""
    attend, project, fuse = (layers.ResidualAttention.forward, layers.ResidualMLP.forward,
                             blocks.JointFusionLayer._fuse)

    def attention(self, x):
        _, tokens, _ = x.shape
        scores = self.attn.num_heads * tokens * tokens * x.element_size()
        return _grouped(lambda part: attend(self, part), x, 0, scores)

    def mlp(self, x):
        # [rows, tokens, C] in the fusion layers and [1, stems, Fr, T, C] in the rest
        dim = 0 if x.dim() == 3 else 1
        hidden = x.numel() // x.shape[dim] // x.shape[-1] * self.mlp[0].out_features
        return _grouped(lambda part: project(self, part), x, dim, hidden * x.element_size())

    def fusion(self, x, skip):
        # A stem at a time, since it stacks, reorders and widens copies of all it is given
        out = None
        for index in range(x.shape[0]):
            part = fuse(self, x[index:index + 1], skip[index:index + 1])
            if out is None:
                out = part.new_empty((x.shape[0], *part.shape[1:]))
            out[index:index + 1] = part
        return out

    layers.ResidualAttention.forward = attention
    layers.ResidualMLP.forward = mlp
    blocks.JointFusionLayer._fuse = fusion


def halve_precision():
    """Run the model at half precision on Apple's GPU, as Meta does on CUDA. It took a
    window from 45 s to 39 s on an M4 Pro, -61 dB from full precision. Not bfloat16,
    which Meta uses, as that came to -43 dB for the same time."""
    autocast = DeFormer._body_autocast

    def body_autocast(self, x):
        if x.device.type == "mps":
            return torch.autocast("mps", dtype=torch.float16)
        return autocast(self, x)

    DeFormer._body_autocast = body_autocast


def report_progress():
    """Draw a bar per input, as demucs does. Meta's own only prints a finished input."""
    starts_of, separate = inference.Separator._window_starts, inference.Separator.separate_tensor

    def window_starts(self, n_samples):
        starts = starts_of(self, n_samples)
        self.windows = len(starts)
        return starts

    def separate_tensor(self, wav):
        done = 0

        def step(_module, inputs, _output):
            nonlocal done
            done += inputs[0].shape[0]
            print(f"\r{done * 100 // self.windows}%|", end="", file=sys.stderr, flush=True)

        print("\r0%|", end="", file=sys.stderr, flush=True)
        hook = self.model.register_forward_hook(step)
        try:
            return separate(self, wav)
        finally:
            hook.remove()
            print(file=sys.stderr, flush=True)

    inference.Separator._window_starts = window_starts
    inference.Separator.separate_tensor = separate_tensor


if __name__ == "__main__":
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(MPS_SHARE)
    shrink()
    halve_precision()
    report_progress()
    cli.main()
