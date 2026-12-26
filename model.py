"""The backbone: a patch encoder, a causal encoder, a causal forecaster, and an EMA teacher.

A window of values [B, T_raw, 1] becomes T patches. The patch encoder (a GRU over the values
of a patch) gives e. The encoder layers give h. The forecaster layers read h and give f, the
forecast of the next h. The teacher is an EMA copy of the patch encoder and of the encoder
layers. The module names are the names of the paper checkpoints, so each paper save loads.

TimestralBackbone has the same parts with the blocks of Timestral (timestral_blocks.py), and
the query tokens of Timestral as an option of its forecaster.
"""
import copy
import functools
import json
import math
import re
from collections import OrderedDict

import torch
import torch._functorch.config
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import kernels
import timestral_blocks as TB

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def autocast(dtype):
    """The precision of a part of the model. The contexts nest: a layer sets fp32 for its
    residual stream, and its attention, feed-forward and convolution set their own dtype."""
    if dtype == "fp32":
        return torch.amp.autocast("cuda", enabled=False)
    return torch.amp.autocast("cuda", dtype=DTYPES[dtype], enabled=True)


def to_device(t, device):
    """t on the device. From the CPU to a GPU, the copy goes through pinned memory: the CPU does not wait for it."""
    device = torch.device(device)
    if device.type == "cuda" and t.device.type == "cpu":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


class HostCopy:
    """A copy of a tensor on the CPU. The GPU makes the copy of a GPU tensor after the work before it in its queue,
    and the CPU goes on: get() waits for the copy only, not for the later work of the GPU."""

    def __init__(self, t):
        self.value, self.event = t, None
        if t.is_cuda:
            self.value = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            self.value.copy_(t, non_blocking=True)
            self.event = torch.cuda.Event()
            self.event.record()

    def get(self):
        if self.event is not None:
            self.event.synchronize()
        return self.value


@functools.lru_cache(maxsize=64)
def causal_mask(T, device=None):
    """[T, T]: 0 on and below the diagonal, -inf above. One copy for each T and device: a new copy
    from the CPU at each call would make the CPU wait for the GPU."""
    mask = (torch.triu(torch.ones(T, T, device=device)) == 1).transpose(0, 1)
    return mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, 0.0)


# ----------------------------------------------------------------------------- normalisation

def leading_zero_count(x):
    """The count of zeros before the first nonzero value of each series, [B, 1, C]."""
    nonzero = x != 0
    first = nonzero.float().argmax(dim=1, keepdim=True)
    return torch.where(nonzero.any(dim=1, keepdim=True), first, torch.full_like(first, x.shape[1]))


def zero_union_padding(values, *sources):
    """``values`` with the longest left padding of ``sources`` set to 0 (mixup)."""
    z = torch.stack([leading_zero_count(s) for s in sources]).amax(dim=0)
    t = torch.arange(values.shape[1], device=values.device).view(1, -1, 1)
    return values.masked_fill(t < z, 0.0)


# The rules of the values that are not observed (TimestralBackbone ``missing``). "timestral" (#518): NaN marks each
# value that is not observed. A finite 0 is a value. "zeros": the rules before #518, the rules of our backbone.
MISSING_RULES = ("timestral", "zeros")


def not_observed(x, missing="zeros"):
    """[B, T_raw, C] bool: the values of x that are not observed. ``missing`` "timestral": each value that is not
    finite, NaN in the rows of data.py (timestral forecaster.py, _as_context). "zeros": the zeros before the first
    nonzero value of each series, the left padding of the rows before #518."""
    if missing == "timestral":
        return ~x.isfinite()
    t = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
    return t < leading_zero_count(x)


def patch_padding(pad_mask, W):
    """[B, T_raw, C] values that are not observed -> [B, T, C]: a patch is padding when it has no observed value."""
    B, T_raw, C = pad_mask.shape
    return pad_mask.reshape(B, T_raw // W, W, C).all(dim=2)


def observed_first(x, seen):
    """x [B, T, C] with the observed values of each series first, in their order, then its last value again.
    ``seen`` [B, T, C]: the count of the observed values up to each value. Value k is the first value t with
    seen[t] > k."""
    B, T, C = x.shape
    k = torch.arange(T, device=x.device).expand(B, C, T).contiguous()
    order = torch.searchsorted(seen.transpose(1, 2).contiguous(), k, right=True).clamp(max=T - 1)
    return x.gather(1, order.transpose(1, 2))


class EWMNorm(nn.Module):
    """The EWMA normaliser. The statistics start from the first patch of observed values and read the observed
    values only (not_observed with ``missing``): a value that is not observed keeps the statistics of the observed
    value before it. Such a value gets 0. The span is 128 values. With the left padding only (the rules before
    #518), the numbers are those of the code before #518."""

    def __init__(self, span=128, patch_size=16, eps=1e-5, missing="zeros"):
        super().__init__()
        self.alpha, self.patch_size, self.eps, self.missing = 2.0 / (span + 1.0), patch_size, eps, missing
        self.register_buffer("leading_zero_pad", torch.ones((), dtype=torch.bool))
        self.mean = self.stdev = self.pad_mask = self.start_mask = None

    def forward(self, x):
        with autocast("fp32"):
            T, W = x.shape[1], self.patch_size
            pad = not_observed(x, self.missing)
            seen = (~pad).cumsum(dim=1)
            xs = observed_first(x.masked_fill(pad, 0.0) if self.missing == "timestral" else x, seen)
            mean, var = self.statistics(xs.to(torch.float64), seen[:, -1:])
            back = (seen - 1).clamp(min=0)
            self.mean = mean.gather(1, back).to(x.dtype).detach()
            self.stdev = torch.sqrt(var.gather(1, back)).to(x.dtype).detach()
            self.pad_mask, self.start_mask = pad, seen <= W
            x = (x - self.mean) / self.stdev.clamp(min=self.eps)
            return x.masked_fill(self.pad_mask, 0.0)

    def statistics(self, xs, n_real):
        """(mean, variance) [B, T, C] of the EWMA of the observed values xs (observed_first), from the mean and the
        variance of the first patch of them. ``n_real`` [B, 1, C]: the count of the observed values."""
        T, W = xs.shape[1], self.patch_size
        head = xs[:, :W]
        keep = (torch.arange(head.shape[1], device=xs.device).view(1, -1, 1) < n_real).to(xs.dtype)
        count = keep.sum(dim=1, keepdim=True).clamp(min=1)
        init_mean = (head * keep).sum(dim=1, keepdim=True) / count
        init_var = ((head - init_mean) ** 2 * keep).sum(dim=1, keepdim=True) / count
        steps = torch.arange(T, device=xs.device, dtype=torch.float64)
        decay = ((1.0 - self.alpha) ** steps).view(1, T, 1)
        inv_decay, shift = 1.0 / decay, decay * (1.0 - self.alpha)
        mean = self.alpha * torch.cumsum(xs * inv_decay, dim=1) * decay + shift * init_mean
        var = self.alpha * torch.cumsum((xs - mean) ** 2 * inv_decay, dim=1) * decay + shift * init_var
        return mean, var


class MeanStdNorm(nn.Module):
    """The instance normalisation of ablation row 4: one mean and one standard deviation over the
    context of each window, which ends at ``context_end``. No value after the context enters
    them (the mean/std scaling of Moirai 1.0, in float64)."""

    def __init__(self, patch_size=16):
        super().__init__()
        self.patch_size = patch_size   # the patch of the backbone, which the head reads
        self.register_buffer("mean_std_scaling", torch.ones((), dtype=torch.bool))
        self.register_buffer("leading_zero_pad", torch.ones((), dtype=torch.bool))
        self.mean = self.stdev = self.pad_mask = None

    def forward(self, x, context_end):
        t = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
        pad = t < leading_zero_count(x)
        x64, obs = x.to(torch.float64), (~pad & (t < context_end)).to(torch.float64)
        div = lambda a, b: a / torch.where(b == 0, torch.ones_like(b), b)
        n = obs.sum(dim=1, keepdim=True)
        loc = div((x64 * obs).sum(dim=1, keepdim=True), n)
        var = div((((x64 - loc) ** 2) * obs).sum(dim=1, keepdim=True), n - 1)
        self.mean, self.stdev, self.pad_mask = loc.float(), torch.sqrt(var + 1e-5).float(), pad
        return ((x - self.mean) / self.stdev).masked_fill(pad, 0.0)


def causal_stats(x, observed, patch, min_scale=TB.MIN_SCALE):
    """(mean, standard deviation), each [B, T, C] like x: at each value, the statistics of the
    observed values up to the end of its patch. Welford sums in float64, the Bessel correction,
    and the floor ``min_scale`` (timestral scaler.py, compute_causal_statistics and
    causal_patch_loc_scale)."""
    with torch.no_grad():
        x64, w = x.to(torch.float64), observed.to(torch.float64)
        count = torch.cumsum(w, dim=1).clamp_min(1.0)
        means = torch.cumsum(w * x64, dim=1) / count
        before = torch.zeros_like(means)
        before[:, 1:] = means[:, :-1]
        m2 = torch.cumsum((x64 - before) * (x64 - means) * w, dim=1)
        scales = torch.sqrt(m2 / (count - 1.0).clamp(min=1.0)).clamp(min=min_scale)
        B, T, C = x.shape
        end = lambda s: s.to(x.dtype).view(B, T // patch, patch, C)[:, :, -1:].expand(-1, -1, patch, -1)
        return end(means).reshape(B, T, C), end(scales).reshape(B, T, C)


class CausalNorm(nn.Module):
    """The input block of Timestral: asinh((x - mean) / std), with the statistics of
    ``causal_stats``. A value that is not observed (not_observed with ``missing``) gets 0, and no
    statistic reads it (timestral scaler.py, apply_affine_asinh_masked). The attributes have the
    names of the other normalisers: mean and stdev at each value, pad_mask (the values that are not
    observed), and start_mask, which is pad_mask: no statistic reads a later patch, thus there is no
    start window. The buffer marks the block in a save."""

    def __init__(self, patch_size=16, min_scale=TB.MIN_SCALE, missing="zeros"):
        super().__init__()
        self.patch_size, self.eps, self.missing = patch_size, min_scale, missing
        self.register_buffer("causal_asinh", torch.ones((), dtype=torch.bool))
        self.mean = self.stdev = self.pad_mask = self.start_mask = None

    def forward(self, x):
        with autocast("fp32"):
            x = x.float()
            pad = not_observed(x, self.missing)
            if self.missing == "timestral":   # a statistic reads such a value at the weight 0, and 0 * NaN is NaN
                x = x.masked_fill(pad, 0.0)
            self.mean, self.stdev = causal_stats(x, ~pad, self.patch_size, self.eps)
            self.pad_mask = self.start_mask = pad
            scaled = ((x - self.mean) / self.stdev.clamp_min(torch.finfo(x.dtype).eps)).masked_fill(pad, 0.0)
            return torch.where(pad, scaled, scaled.asinh())


# ----------------------------------------------------------------------------- patch encoders

class GRUEncoder(nn.Module):
    """Each patch is a sequence of W values for a bidirectional GRU of 2 layers. The last
    hidden states, a projection and a skip of the patch give e. The GRU of the student runs
    under a gradient checkpoint, as in the paper runs (at batch 256: 16,384 sequences of a patch).

    ``flags`` (the Timestral backbone): the count of the flags of the missing values. They come
    after the values of the patch, as for the Timestral patch embedding. Each step of the GRU then
    reads a value and its flag (a label value gets the flag 0), and the skip reads all inputs."""

    def __init__(self, W, H, hidden=128, flags=0):
        super().__init__()
        self.W, self.flags, self.dtype = W, flags, "fp32"   # load_backbone sets the precision of a frozen pass
        self.gru = nn.GRU(input_size=2 if flags else 1, hidden_size=hidden, num_layers=2,
                          batch_first=True, bidirectional=True)
        self.proj = nn.Linear(hidden * 2, H)
        self.skip = nn.Linear(W + flags, H)
        self.layer_norm = nn.LayerNorm(H)

    def last_hidden(self, flat):
        _, hidden = self.gru(flat)
        return torch.cat([hidden[-2], hidden[-1]], dim=-1)

    def steps(self, x):
        """[B, T, C, W + flags] -> [B * T * C, W, 1 or 2]: the steps of the GRU."""
        if not self.flags:
            return x.reshape(-1, self.W, 1)
        n = self.flags
        values = torch.cat([x[..., :n], x[..., 2 * n:]], dim=-1)
        flags = F.pad(x[..., n:2 * n], (0, self.W - n))
        return torch.stack([values, flags], dim=-1).reshape(-1, self.W, 2)

    def forward(self, x):                                   # x: [B, T, C, W + flags]
        with autocast(self.dtype):
            flat = self.steps(x)
            if self.training:
                h = checkpoint(self.last_hidden, flat, use_reentrant=False)
            else:
                h = self.last_hidden(flat)
            h = self.proj(h).reshape(*x.shape[:-1], -1)
            return self.layer_norm(h + self.skip(x))


class TimesFMEncoder(nn.Module):
    """The residual block of TimesFM as the patch encoder (ablation row 6). No layer norm."""

    def __init__(self, W, H):
        super().__init__()
        self.hidden_layer = nn.Sequential(nn.Linear(W, H), nn.SiLU())
        self.output_layer = nn.Linear(H, H)
        self.residual_layer = nn.Linear(W, H)

    def forward(self, x):
        return self.output_layer(self.hidden_layer(x)) + self.residual_layer(x)


class PatchEmbedding(nn.Module):
    """The patch embedding of Timestral: output(silu(hidden(x))) + residual(x), with biases and
    a hidden width of 4 times the width. The input of a patch: its values, the flags of its
    missing values, then the labels when the model reads them (timestral model.py,
    PatchRepresentation, and layers.py, ResidualBlock). No norm follows it."""

    def __init__(self, inputs, width):
        super().__init__()
        self.hidden_layer = nn.Linear(inputs, 4 * width)
        self.output_layer = nn.Linear(4 * width, width)
        self.residual_layer = nn.Linear(inputs, width)

    def forward(self, x):
        with autocast("fp32"):
            x = x.float()
            return self.output_layer(F.silu(self.hidden_layer(x))) + self.residual_layer(x)


class EncoderBank(nn.Module):
    """One patch encoder for each patch size (the Moirai-style model). The input width names
    the patch size: P values and the 6 values of the time-scale embedding."""

    def __init__(self, encoders, tail):
        super().__init__()
        self.tail = tail
        self.encoders = nn.ModuleDict({str(p): encoders[p] for p in sorted(encoders)})

    def forward(self, x):
        return self.encoders[str(x.shape[-1] - self.tail)](x)


class LabelEmbedding(nn.Module):
    """A small table of the frequency or the seasonality ids (3 values for each id)."""

    def __init__(self, n, dim):
        super().__init__()
        self.embedding = nn.Embedding(n, dim)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, ids):
        return self.embedding(ids)


# ----------------------------------------------------------------------------- transformer layer

class CausalConv(nn.Module):
    """A depthwise causal convolution over the patches, padded on the left."""

    def __init__(self, d, kernel):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(d, d, kernel_size=kernel, groups=d, bias=False)

    def forward(self, x):
        return self.conv(F.pad(x, (self.kernel - 1, 0)))


class Layer(nn.Module):
    """A pre-norm causal transformer layer. The convolution feeds the attention input only.
    QK-norm and an RMS norm of the attention output. The residual stream is fp32. The
    attention, the feed-forward net and the convolution run in ``dtype``. ``attn_scale`` and
    ``branch_scale`` come from muP (None: no muP)."""

    output_weights = ("self_attn.out_proj.weight", "linear2.weight")   # muP: zero at init in the last layer

    def __init__(self, d, nhead, dropout=0.1, conv=3, dtype="bf16"):
        super().__init__()
        self.nhead, self.dtype, self.p = nhead, dtype, dropout
        self.attn_scale = self.branch_scale = None
        self.self_attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True, bias=False)
        self.q_norm = nn.RMSNorm(d // nhead)
        self.k_norm = nn.RMSNorm(d // nhead)
        self.attn_out_rms = nn.RMSNorm(d)
        self.linear1 = nn.Linear(d, 4 * d, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(4 * d, d, bias=False)
        self.norm1 = nn.LayerNorm(d, bias=False)
        self.norm2 = nn.LayerNorm(d, bias=False)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.depthwise_conv = CausalConv(d, conv) if conv > 0 else None

    def set_scales(self, attn_scale=None, branch_scale=None):
        """The muP scales. They are buffers, so a save holds them."""
        device = self.self_attn.in_proj_weight.device
        if attn_scale is not None:
            self.register_buffer("attn_logit_scale", torch.tensor(float(attn_scale), device=device))
            self.attn_scale = float(attn_scale)
        if branch_scale is not None:
            self.register_buffer("residual_branch_scale", torch.tensor(float(branch_scale), device=device))
            self.branch_scale = float(branch_scale)

    def branch(self, out):
        return out if self.branch_scale is None else out * self.branch_scale

    def attention(self, x, mask):
        B, T, d = x.shape
        hd = d // self.nhead
        mha = self.self_attn
        with autocast(self.dtype):
            q, k, v = F.linear(x, mha.in_proj_weight, mha.in_proj_bias).split(d, dim=-1)
            q, k, v = (t.view(B, T, self.nhead, hd).transpose(1, 2) for t in (q, k, v))
            q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
            if mask.dim() == 3:                             # DropKey: [B * nhead, T, T]
                mask = mask.reshape(B, self.nhead, T, T)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask.to(v.dtype), dropout_p=self.p if self.training else 0.0,
                scale=self.attn_scale)
            out = F.linear(out.transpose(1, 2).reshape(B, T, d), mha.out_proj.weight, mha.out_proj.bias)
        return self.dropout1(self.attn_out_rms(out.float()))

    def forward(self, x, mask):
        with autocast("fp32"):
            y = x
            if self.depthwise_conv is not None:
                with autocast(self.dtype):
                    y = self.depthwise_conv(x.transpose(1, 2)).transpose(1, 2)
                y = y.float()
            x = x + self.branch(self.attention(self.norm1(y), mask))
            y = self.norm2(x)
            with autocast(self.dtype):
                y = self.linear2(self.dropout(F.gelu(self.linear1(y))))
            return x + self.branch(self.dropout2(y.float()))


# ----------------------------------------------------------------------------- the backbone

class Stack(nn.Module):
    """The patch encoder, the encoder layers and the forecaster layers. Its name in a save is
    ``transformer``."""

    def __init__(self, patch_encoder, d, nhead, n_encoder, n_forecaster, dropout, conv, dtype):
        super().__init__()
        self.input_to_latent = patch_encoder
        self.encoder_layers = nn.ModuleList(
            [Layer(d, nhead, dropout, conv, dtype) for _ in range(n_encoder)])
        self.layers = nn.ModuleList(
            [Layer(d, nhead, dropout, conv, dtype) for _ in range(n_forecaster)])


class Backbone(nn.Module):
    """The model of the paper. ``sphere``: each latent e, h and f at the norm sqrt(width).
    ``patch_sizes``: the 5 patch sizes of the Moirai-style model, with a value head each.
    make_teacher() adds the EMA teacher. The arguments ``pad`` and ``valid`` of the methods are
    for TimestralBackbone: this model reads the left padding as patches of zeros. ``window``: the
    patches of a training window (1,024 values), which the head and the score read. ``missing``:
    the rules of the values that are not observed (MISSING_RULES), those before #518."""

    arch, query_tokens, window, missing = "ours", False, 64, "zeros"

    def __init__(self, width=320, heads=8, encoder_layers=6, forecaster_layers=6, patch=16,
                 patch_sizes=(), patch_embedding="gru", dropout=0.1, dropkey=0.7, conv=3,
                 dtype="bf16", sphere=True, n_freqs=15, n_seasonalities=10,
                 label_dim=3, value_quantiles=0, norm="ewma"):
        super().__init__()
        self.width, self.nhead, self.W, self.dropkey = width, heads, patch, dropkey
        self.patch_sizes = tuple(sorted(patch_sizes)) or (patch,)
        self.value_heads = None
        if value_quantiles:
            self.value_heads = nn.ModuleDict(
                {str(p): nn.Linear(width, value_quantiles * p) for p in self.patch_sizes})
        self.rev_norm = EWMNorm(patch_size=patch) if norm == "ewma" else MeanStdNorm(patch)
        self.freq_embedding = LabelEmbedding(n_freqs, label_dim)
        self.seasonality_embedding = LabelEmbedding(n_seasonalities, label_dim)
        make = {"gru": GRUEncoder, "timesfm": TimesFMEncoder}[patch_embedding]
        tail = 2 * label_dim
        if patch_sizes:
            self.encoder = EncoderBank({p: make(p + tail, width) for p in self.patch_sizes}, tail)
        else:
            self.encoder = make(patch + tail, width)
        # The patch encoder has 2 names in a save: encoder.* and transformer.input_to_latent.*
        self.transformer = Stack(self.encoder, width, heads, encoder_layers, forecaster_layers,
                                 dropout, conv, dtype)
        self.sphere_on = sphere
        if sphere:
            self.transformer.register_buffer("latent_sphere", torch.ones(()))
        # The paper runs built an unused channel-mixing module here, with 2 random matrices.
        # Draw them: the random numbers of each later step then stay those of the paper runs.
        torch.randn(width, width), torch.randn(width, width)

    def student_parts(self):
        """{the name of the teacher copy: the part of the student}: the patch encoder and the
        encoder layers."""
        return {"teacher_input_to_latent": self.transformer.input_to_latent,
                "teacher_encoder_layers": self.transformer.encoder_layers}

    def make_teacher(self):
        """The EMA teacher: a copy of the parts of ``student_parts``. It takes no gradient and
        stays in eval mode (no DropKey, no dropout)."""
        for name, part in self.student_parts().items():
            setattr(self, name, copy.deepcopy(part))
        for name in self.student_parts():
            for p in getattr(self, name).parameters():
                p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, "teacher_encoder_layers"):
            for name in self.student_parts():
                getattr(self, name).eval()
        return self

    def sphere(self, x):
        if not self.sphere_on:
            return x
        x32 = x.float()
        radius = math.sqrt(x.shape[-1])
        return (x32 * (radius / x32.norm(dim=-1, keepdim=True).clamp_min(1e-12))).to(x.dtype)

    def inputs(self, x_norm, freq_ids, seasonality_ids, freq_embs=None, seasonality_embs=None,
               patch=None, pad=None):
        """[B, T_raw, C] -> [B, T, C, P + 6]: the patches and the 2 label embeddings. Mixup
        gives the embeddings, else the ids give them."""
        B, T_raw, C = x_norm.shape
        P = patch or self.W
        x = x_norm.view(B, T_raw // P, P, C).permute(0, 1, 3, 2)
        return self.add_labels(x, freq_ids, seasonality_ids, freq_embs, seasonality_embs)

    def add_labels(self, x, freq_ids, seasonality_ids, freq_embs=None, seasonality_embs=None):
        """[B, T, C, F] -> [B, T, C, F + 6]: each patch with the 2 label embeddings of its row."""
        B, C = x.shape[0], x.shape[2]
        for table, ids, embs in ((self.freq_embedding, freq_ids, freq_embs),
                                 (self.seasonality_embedding, seasonality_ids, seasonality_embs)):
            embs = table(ids) if embs is None else embs
            x = torch.cat([x, embs.view(B, 1, 1, -1).expand(B, x.shape[1], C, embs.shape[-1])], dim=-1)
        return x

    def dropkey_mask(self, T, N, device):
        """The causal mask of the encoder layers, with each key below the diagonal dropped with
        the probability ``dropkey``. One draw for each row, shared by the heads and the layers."""
        causal = causal_mask(T, device)
        below = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=-1)
        drop = (torch.rand(N, T, T, device=device) < self.dropkey) & below.unsqueeze(0)
        mask = torch.where(drop, torch.tensor(float("-inf"), device=device),
                           causal.unsqueeze(0).expand(N, -1, -1))
        return mask.unsqueeze(1).expand(-1, self.nhead, -1, -1).reshape(N * self.nhead, T, T)

    def forward(self, xr, pad=None):
        """[B, T, C, P + 6] -> (f, h, e), each [B, T, C, H]. f is the forecast of the next h."""
        e = self.transformer.input_to_latent(xr)
        B, T, C, H = e.shape
        x = self.sphere(e).permute(0, 2, 1, 3).reshape(B * C, T, H)
        mask = causal_mask(T, x.device)
        if self.training and self.dropkey > 0:
            mask = self.dropkey_mask(T, B * C, x.device)
        for layer in self.transformer.encoder_layers:
            x = layer(x, mask)
        x = x.float()
        h = x.clone()
        f = self.forecaster(x)
        unflat = lambda t: t.reshape(B, C, T, H).permute(0, 2, 1, 3)
        return unflat(f), unflat(h), e

    def forecaster(self, x, valid=None):
        """The forecaster layers on [B * C, T, H], at the sphere in and out. In training, each
        layer but the last runs under a gradient checkpoint, as in the paper runs."""
        mask = causal_mask(x.shape[1], x.device)
        x = self.sphere(x)
        n = len(self.transformer.layers)
        for i, layer in enumerate(self.transformer.layers):
            if self.training and x.requires_grad and i < n - 1:
                x = checkpoint(layer, x, mask, use_reentrant=False)
            else:
                x = layer(x, mask)
        return self.sphere(x.float())

    @torch.no_grad()
    def teacher(self, xr, pad=None):
        """The targets h of the teacher: the full context, no DropKey, no dropout."""
        x = self.sphere(self.teacher_input_to_latent(xr))
        B, T, C, H = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B * C, T, H).float()
        mask = causal_mask(T, x.device)
        for layer in self.teacher_encoder_layers:
            x = layer(x, mask)
        return x.float().reshape(B, C, T, H).permute(0, 2, 1, 3)

    @torch.no_grad()
    def update_teacher(self, tau):
        """theta_T <- tau * theta_T + (1 - tau) * theta_S. At tau = 0 the teacher takes the
        student weights (ablation row 11)."""
        teacher = [p for name in self.student_parts() for p in getattr(self, name).parameters()]
        student = [p for part in self.student_parts().values() for p in part.parameters()]
        for t, s in zip(teacher, student):
            if tau == 0.0:
                t.copy_(s)
            else:
                t.mul_(tau).add_(s.detach(), alpha=1.0 - tau)

    def rollout(self, f, scale, depth, valid=None):
        """f^(1) .. f^(depth): the forecaster on its own output. Each copy goes back in at the
        norm ``scale`` [B, 1, C, 1], the mean norm of h over the real patches of its window.
        ``valid`` [B * C, T]: the keys of the forecaster (TimestralBackbone)."""
        B, T, C, H = f.shape
        seq = f.permute(0, 2, 1, 3).reshape(B * C, T, H)
        norm = scale.permute(0, 2, 1, 3).reshape(B * C, 1, 1).to(seq.dtype)
        out = []
        for _ in range(depth):
            seq = self.forecaster(seq * (norm / seq.norm(dim=-1, keepdim=True).clamp_min(1e-12)), valid)
            out.append(seq.reshape(B, C, T, H).permute(0, 2, 1, 3))
        return out


def window_latent_norm(latents, pad):
    """[B, 1, C, 1]: the mean norm of the latents over the real patches of each window."""
    norms = latents.detach().float().norm(dim=-1)
    real = ~pad.to(norms.device)
    count = real.sum(1, keepdim=True)
    mean_real = (norms * real).sum(1, keepdim=True) / count.clamp_min(1)
    return torch.where(count > 0, mean_real, norms.mean(1, keepdim=True)).unsqueeze(-1)


# ----------------------------------------------------------------------------- the Timestral backbone

class Series:
    """The series of the rows of a batch of --covariates (data.py): ``ids`` and ``roles`` [N] on the device of the
    model, and ``inverse`` [N] on the CPU, the index of the series of each row in 0 .. ``count`` - 1. The rows of a
    series read each other in the variate attention (TB.variate_mask) and share their forecast blocks."""

    def __init__(self, group_ids, roles, device):
        _, self.inverse = torch.unique(group_ids.cpu(), return_inverse=True)
        self.count = int(self.inverse.max()) + 1 if len(self.inverse) else 0
        self.ids, self.roles = to_device(group_ids, device), to_device(roles, device)

    def covariate(self):
        """[N]: the past covariate rows."""
        return self.roles == TB.ROLE_PAST_COV

    def blocks(self, start, T, K):
        """(anchor, active), each [N, T] on the CPU: the forecast blocks of TB.sample_blocks, one draw for each
        series, which starts after the first real patch of its rows. ``start`` [N]: first_patches + 1, the patch
        after the first real patch of each row, and T + 1 for a row of padding only. Thus a series of padding rows
        only has no block. K None: the blocks of 1 patch of TB.unit_blocks, with no random draw."""
        first = torch.full((self.count,), T, dtype=start.dtype).scatter_reduce(0, self.inverse, start, "amin")
        anchor, active = TB.unit_blocks(first, T) if K is None else TB.sample_blocks(first, T, K)
        return anchor[self.inverse], active[self.inverse]


def first_patches(pad, series=None):
    """[N]: the first real patch of each row (TB.first_real), after which tiled_queries draws the forecast blocks.
    With ``series``, a row of padding only gives T: thus it does not move the start of its series (Series.blocks), as
    the released group_first_observed_patch ignores a row with no observed value. ``pad`` [N, T]."""
    first = TB.first_real(pad)
    return first if series is None else torch.where(pad.all(dim=1), pad.shape[1], first)


class TimestralStack(nn.Module):
    """The patch encoder, the encoder layers and the forecaster layers of TimestralBackbone, with
    the RMSNorm at the end of each stack, the RoPE tables and the query vector. Block i, counted
    from 1 over the encoder then the forecaster, has the variate attention when i is a multiple of
    4: with 4 + 4 layers, the blocks 4 and 8 of Timestral-5M."""

    def __init__(self, patch_encoder, width, heads, n_encoder, n_forecaster, query_tokens, **layer):
        super().__init__()
        variate = lambda i: (i + 1) % TB.VARIATE_EVERY == 0
        self.input_to_latent = patch_encoder
        self.encoder_layers = nn.ModuleList(
            [TB.TimestralLayer(width, heads, variate(i), **layer) for i in range(n_encoder)])
        self.layers = nn.ModuleList(
            [TB.TimestralLayer(width, heads, variate(n_encoder + i), **layer) for i in range(n_forecaster)])
        self.encoder_norm, self.forecaster_norm = TB.RMSNorm(width), TB.RMSNorm(width)
        self.rope = TB.Rotary(width // heads)
        if query_tokens:   # zeros at init, as forecast_query of Timestral
            self.forecast_query = nn.Parameter(torch.zeros(width))


class TimestralBackbone(Backbone):
    """The blocks of Timestral in our model (issue #513): the patch encoder, the encoder, the
    forecaster and the EMA teacher of Backbone, with the input block, the patch embedding and the
    layers of Timestral (timestral_blocks.py). A context token reads the patches from the first
    real patch of its window on. h and f leave their stack through an RMSNorm.

    ``query_tokens``: the forecaster reads the latents h, then one query token for each patch.
    The query token of patch p gives the forecast of the latent of p from the patches before its
    forecast block (``queries``). The blocks have 1 to ``block_size`` patches (``tiled_queries``).

    The flags of our blocks: ``norm`` "ewma", ``patch_embedding`` "gru", ``labels`` (the label
    embeddings in each patch), ``sphere``, ``qk_norm``, ``attn_out_norm``, ``block_norm``
    "layer", ``ffn`` "gelu", ``dropout``, ``dropkey``, and muP (mup_setup). A save holds the
    arguments (the buffer arch_config). ``sphere``, the default of train.py: the forecaster reads
    the latents h at the norm sqrt(width), and gives f at this norm. The patch embedding e and
    the query tokens do not go on the sphere.

    ``missing``: the rules of the values that are not observed (MISSING_RULES). "timestral", the
    rules of Timestral (#518): NaN marks them, and a query token of a row that starts after its
    series stays active. "zeros", the rules before #518: the zeros before the first nonzero value
    are the padding, and such a query token is not active (TB.reading_queries). Only an arch_config
    with "timestral" holds the key: thus a save before #518 loads with "zeros"."""

    arch = "timestral"

    def __init__(self, width=320, heads=5, encoder_layers=6, forecaster_layers=6, patch=16,
                 patch_embedding="timestral", dropout=0.0, dropkey=0.0, conv=3, dtype="bf16",
                 sphere=False, norm="timestral", labels=False, query_tokens=False, block_size=8,
                 qk_norm=False, attn_out_norm=False, block_norm="rms", ffn="swiglu", window=64,
                 n_freqs=15, n_seasonalities=10, label_dim=3, missing="zeros", late_queries=None):
        nn.Module.__init__(self)
        if missing not in MISSING_RULES:
            raise ValueError(f"missing {missing!r}: give one of {MISSING_RULES}")
        # The query tokens of a row that starts after its series: "off" (the default, the rule of the incident of
        # 2026-12-10: with "on" their gradient grows with no bound in our model), or "on" as in Timestral.
        late_queries = late_queries or "off"
        if late_queries not in ("on", "off"):
            raise ValueError(f"late_queries {late_queries!r}: give on or off")
        config = dict(arch=self.arch, width=width, heads=heads, encoder_layers=encoder_layers,
                      forecaster_layers=forecaster_layers, patch=patch, patch_embedding=patch_embedding,
                      dropout=dropout, dropkey=dropkey, conv=conv, sphere=sphere, norm=norm, labels=labels,
                      query_tokens=query_tokens, block_size=block_size, qk_norm=qk_norm,
                      attn_out_norm=attn_out_norm, block_norm=block_norm, ffn=ffn, window=window)
        if missing != "zeros":   # the arch_config of a save before #518 has no such key
            config.update(missing=missing, late_queries=late_queries)
        self.width, self.nhead, self.W, self.dropkey = width, heads, patch, dropkey
        self.patch_sizes, self.value_heads = (patch,), None
        self.labels, self.query_tokens, self.block_size, self.window = labels, query_tokens, block_size, window
        self.missing, self.late_queries = missing, late_queries
        self.rev_norm = (CausalNorm(patch, missing=missing) if norm == "timestral"
                         else EWMNorm(patch_size=patch, missing=missing))
        self.freq_embedding = LabelEmbedding(n_freqs, label_dim)
        self.seasonality_embedding = LabelEmbedding(n_seasonalities, label_dim)
        tail = 2 * label_dim if labels else 0
        self.encoder = (PatchEmbedding(2 * patch + tail, width) if patch_embedding == "timestral"
                        else GRUEncoder(patch + tail, width, flags=patch))
        self.transformer = TimestralStack(
            self.encoder, width, heads, encoder_layers, forecaster_layers, query_tokens, conv=conv,
            dropout=dropout, dtype=dtype, qk_norm=qk_norm, attn_out_norm=attn_out_norm,
            block_norm=block_norm, ffn=ffn)
        self.sphere_on = sphere
        if sphere:
            self.transformer.register_buffer("latent_sphere", torch.ones(()))
        self.fused = False   # True: the time attention of a training step runs kernels.attention (train.build)
        self.checkpointing = True   # False: no gradient checkpoint in the forecaster (compile_layers)
        self.register_buffer("arch_config", torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8))

    def student_parts(self):
        return {**super().student_parts(), "teacher_encoder_norm": self.transformer.encoder_norm}

    def inputs(self, x_norm, freq_ids, seasonality_ids, freq_embs=None, seasonality_embs=None,
               patch=None, pad=None):
        """[B, T_raw, C] -> [B, T, C, F]: the values of each patch, then the flags of its missing
        values (the Timestral patch embedding and the GRU: ``pad`` [B, T_raw, C], the values that are
        not observed, rev_norm.pad_mask), then the 2 label embeddings (with ``labels``)."""
        B, T_raw, C = x_norm.shape
        to_patches = lambda t: t.view(B, T_raw // self.W, self.W, C).permute(0, 1, 3, 2)
        x = to_patches(x_norm)
        encoder = self.transformer.input_to_latent
        if isinstance(encoder, PatchEmbedding) or getattr(encoder, "flags", 0):
            flags = torch.zeros_like(x_norm) if pad is None else pad.to(x_norm.dtype)
            x = torch.cat([x, to_patches(flags)], dim=-1)
        if self.labels:
            x = self.add_labels(x, freq_ids, seasonality_ids, freq_embs, seasonality_embs)
        return x

    def valid_keys(self, pad, N, T, device):
        """[N, T]: the keys of the context of each row (TB.key_validity). ``pad`` [B, T, C]: the
        patches with no observed value (patch_padding), or None (no padding)."""
        if pad is None:
            return torch.ones(N, T, dtype=torch.bool, device=device)
        return TB.key_validity(pad.to(device).permute(0, 2, 1).reshape(N, T))

    def encode(self, xr, pad=None, teacher=False, series=None):
        """(h, e), each [B, T, C, H]: the latents of the encoder after its RMSNorm, and the patch
        embeddings. The encoder reads e as the patch embedding gives it, also with the sphere. In
        training, the encoder of the student drops keys (DropKey). ``series``: the Series of the rows
        of --covariates (C = 1), else None: each row is a series of its own."""
        parts = ("teacher_input_to_latent", "teacher_encoder_layers", "teacher_encoder_norm") if teacher else (
            "input_to_latent", "encoder_layers", "encoder_norm")
        encoder, layers, norm = (getattr(self if teacher else self.transformer, n) for n in parts)
        e = encoder(xr)
        B, T, C, H = e.shape
        x = e.permute(0, 2, 1, 3).reshape(B * C, T, H)
        valid = self.valid_keys(pad, B * C, T, x.device)
        variate = self.variate_mask(series, valid)
        if self.training and not teacher and self.dropkey > 0:   # the kept keys are no interval
            below = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=-1)
            mask = TB.context_mask(valid) & ~((torch.rand(B * C, T, T, device=x.device) < self.dropkey) & below)
        else:
            mask = self.time_mask(valid)
        cos, sin = self.transformer.rope.tables(torch.arange(T, device=x.device))
        for layer in layers:
            x = layer(x, mask, cos, sin) if variate is None else layer(x, mask, cos, sin, variate_mask=variate)
        return norm(x.float()).reshape(B, C, T, H).permute(0, 2, 1, 3), e

    def time_mask(self, valid, anchor=None, active=None):
        """The mask of the time attention: TB.context_mask, or TB.dhf_mask with the forecast blocks ``anchor`` and
        ``active``. With ``fused``, its TB.Intervals. ``valid`` [N, T]: TB.key_validity."""
        if self.fused:
            return TB.intervals(valid, anchor, active)
        return TB.context_mask(valid) if anchor is None else TB.dhf_mask(anchor, active, valid)

    @staticmethod
    def variate_mask(series, valid, n_query=0, query_keys=None):
        """TB.variate_mask of the rows of ``series``, or None with no series. ``valid`` [N, T]: the keys.
        ``query_keys`` [N, n_query]: the query tokens that are keys (None: all)."""
        return None if series is None else TB.variate_mask(series.ids, series.roles, valid, n_query, query_keys)

    def forward(self, xr, pad=None, series=None):
        """[B, T, C, F] -> (f, h, e), each [B, T, C, H]. f is the forecast of the next h. With the
        query tokens, f is None: ``queries`` gives the forecasts. ``series``: see encode."""
        h, e = self.encode(xr, pad, series=series)
        if self.query_tokens:
            return None, h, e
        B, T, C, H = h.shape
        f = self.forecaster(h.permute(0, 2, 1, 3).reshape(B * C, T, H), self.valid_keys(pad, B * C, T, h.device))
        return f.reshape(B, C, T, H).permute(0, 2, 1, 3), h, e

    @torch.no_grad()
    def teacher(self, xr, pad=None, series=None):
        """The targets h of the teacher: the full context, no DropKey, no dropout."""
        return self.encode(xr, pad, teacher=True, series=series)[0]

    def run_forecaster(self, x, mask, positions, n_ctx=None, variate=None, on_sphere=True):
        """The forecaster layers on [N, S, H] with the mask [N, S, S] (or its TB.Intervals) and the
        RoPE positions [S], then its RMSNorm and the sphere. The first ``n_ctx`` tokens are the
        context, and the output is that of the query tokens after them (None: all the tokens).
        ``variate``: the variate mask [S, N, N], or None. The last layer computes no output of the
        context, which no loss, no head and no score reads. In training, each layer before it runs
        under a gradient checkpoint when the layers are not compiled. ``on_sphere`` False: the
        output after the RMSNorm, before the sphere."""
        cos, sin = self.transformer.rope.tables(positions)
        n = len(self.transformer.layers)
        queries_only = n_ctx is not None and n > 0      # the last layer, if any
        for i, layer in enumerate(self.transformer.layers):
            if self.checkpointing and self.training and x.requires_grad and i < n - 1:
                x = checkpoint(layer, x, mask, cos, sin, n_ctx, variate, use_reentrant=False)
            else:
                x = layer(x, mask, cos, sin, n_ctx, variate, queries_only and i == n - 1)
        x = x if n_ctx is None or queries_only else x[:, n_ctx:]
        x = self.transformer.forecaster_norm(x.float())
        return self.sphere(x) if on_sphere else x

    def forecaster(self, x, valid=None):
        """f [N, T, H]: the forecaster layers on the latents [N, T, H]. f_t is the forecast of the
        latent of patch t + 1. ``valid`` [N, T]: the keys (None: all)."""
        N, T, _ = x.shape
        valid = torch.ones(N, T, dtype=torch.bool, device=x.device) if valid is None else valid
        return self.run_forecaster(self.sphere(x), self.time_mask(valid), torch.arange(T, device=x.device))

    def with_queries(self, ctx, k):
        """[N, L + k, H]: the latents ctx [N, L, H], on the sphere when the model has it, then k
        query tokens. A query token is a learned input embedding, as e: it does not go on the
        sphere. forecast_query is 0 at init, and the sphere keeps a token of 0 at 0 and multiplies
        its gradient by sqrt(width) / 1e-12."""
        query = self.transformer.forecast_query.to(ctx.dtype).expand(ctx.shape[0], k, -1)
        return torch.cat([self.sphere(ctx), query], dim=1)

    def queries(self, h, valid, anchor, active, series=None, on_sphere=True):
        """[N, T, H]: the output of the query token of each patch, in the forecast blocks of
        ``anchor`` and ``active`` [N, T] (TB.dhf_mask). h [N, T, H]: the latents of the encoder,
        valid [N, T]: the keys. A query token has the position of its patch. ``series``: see encode.
        The variate attention reads the active query tokens only."""
        T = h.shape[1]
        positions = torch.arange(T, device=h.device).repeat(2)
        return self.run_forecaster(self.with_queries(h, T), self.time_mask(valid, anchor, active), positions, T,
                                   self.variate_mask(series, valid, T, active), on_sphere)

    def tiled_queries(self, h, pad, first=None, series=None, horizon_1=False, on_sphere=True):
        """(q, anchor, active), each [N, T, ...]: one pass of the query tokens, as in training. Random
        forecast blocks of 1 to ``block_size`` patches tile each row from the patch after its first
        real patch (TB.sample_blocks). h [N, T, H]: the latents of the encoder, pad [N, T]: the
        patches with no observed value. q: the output of the query token of each patch, active: the
        patches in a block. ``first``: a HostCopy of first_patches(pad, series), made before. With
        it, the draw on the CPU does not wait for the GPU. ``series``: the rows of a series share
        their blocks (Series.blocks), else a target reads covariate values from inside its block.
        With ``late_queries`` "on", a query token of a row that starts after its series stays
        active, as in Timestral (timestral-reproduction dhf.py, score_weights). With "off", it is
        active only when it reads a valid key of its row before its block (TB.reading_queries).
        ``horizon_1``: blocks of 1 patch with no random draw (TB.unit_blocks), thus each query token
        forecasts its patch from all the patches before it. ``on_sphere`` False: q before the sphere of
        the forecaster (run_forecaster)."""
        start = (first_patches(pad, series) if first is None else first.get()) + 1
        K = None if horizon_1 else self.block_size
        if series is not None:
            draw = series.blocks(start.cpu(), h.shape[1], K)
        else:
            draw = TB.unit_blocks(start, h.shape[1]) if horizon_1 else TB.sample_blocks(start, h.shape[1], K)
        anchor, active = (to_device(t, h.device) for t in draw)
        valid = TB.key_validity(pad)
        if series is not None and self.late_queries == "off":
            active = TB.reading_queries(anchor, active, valid)
        return self.queries(h, valid, anchor, active, series, on_sphere), anchor, active

    def forecast_block(self, ctx, valid, k, series=None):
        """[N, k, H]: the outputs of k query tokens after the latents ctx [N, L, H], the forecasts
        of the latents of the next k patches. valid [N, L]: the keys. ``series``: see encode. A
        query token reads each valid key of its row. The variate attention reads each query token
        (timestral masks.py, build_two_stream_variate_mask). With ``late_queries`` "off", it reads it
        only when its row has a valid key, as in training (TB.reading_queries)."""
        L = ctx.shape[1]
        positions = torch.arange(L + k, device=ctx.device)
        reading = None
        if series is not None and self.late_queries == "off":
            reading = valid.any(dim=1, keepdim=True).expand(-1, k)
        fused = self.fused and not torch.is_grad_enabled()    # the intervals of a pass with no gradient
        mask = TB.forecast_intervals(valid, k) if fused else TB.forecast_mask(valid, k)
        return self.run_forecaster(self.with_queries(ctx, k), mask, positions, L,
                                   self.variate_mask(series, valid, k, reading))

    @torch.no_grad()
    def roll_out(self, h, real, steps, series=None, full_context=False):
        """[n, steps, H]: the latents after the context h [n, T, H] (strategy B4 of score.py).
        ``real`` [n, T]: the real patches. Each forecast goes back in as the next latent, at the
        mean norm of h over the real patches. In training, the distance of 2 tokens is at most
        ``window`` - 1, and RoPE saw no longer distance. Thus without the query tokens, a pass
        reads at most the last ``window`` latents and gives one latent. With the query tokens, a
        pass puts min(``block_size``, the latents left) query tokens after at most the last
        ``window`` - ``block_size`` latents. ``series`` (the multivariate score, with the query
        tokens): the rows of a series read each other. A past covariate row is blank after the
        context (timestral forecaster.py, _block_ar_decode): its latents after the context are
        no keys. ``full_context``: with the query tokens, a pass reads the last ``window`` latents, as
        the forecaster of Timestral reads its full context (its RoPE distances then pass those of
        training by up to ``block_size``)."""
        norms = h.float().norm(dim=-1)
        count = real.sum(1)
        mean = (norms * real).sum(1) / count.clamp_min(1)
        scale = torch.where(count > 0, mean, norms.mean(1)).view(-1, 1, 1)
        seq, valid, out, done = h, TB.key_validity(~real), [], 0
        n_ctx = self.window - self.block_size if self.query_tokens and not full_context else self.window
        while done < steps:
            ctx, ctx_valid = seq[:, -n_ctx:], valid[:, -n_ctx:]
            k = min(self.block_size, steps - done) if self.query_tokens else 1
            tokens = (self.forecast_block(ctx, ctx_valid, k, series) if self.query_tokens
                      else self.forecaster(ctx, ctx_valid)[:, -1:])
            out.append(tokens)
            done += k
            fed = tokens * (scale / tokens.float().norm(dim=-1, keepdim=True).clamp_min(1e-12))
            seq = torch.cat([seq, fed.to(seq.dtype)], dim=1)
            new = valid.new_ones(valid.shape[0], k)   # k new latents, also after a short context
            if series is not None:
                new = new & ~series.covariate()[:, None]
            valid = torch.cat([valid, new], dim=1)
        return torch.cat(out, dim=1)[:, :steps]


# A private setting of torch (torch._functorch.config.activation_memory_budget): measure the memory and the time of a
# step again after an update of torch. With 1.0 (no limit), a step of 256 rows of 8,192 values does not fit in 32 GB.
MEMORY_BUDGET = 0.5
# The budget of the layers with dropout: no limit. With a budget below 1.0, torch 2.9 can compute the random draws of a
# dropout again in the backward, and the backward then reads other masks than the forward (the gradient of a layer
# moved by about 4 % in tests/test_speed.py).
DROPOUT_MEMORY_BUDGET = 1.0


def compile_layers(model, frozen=False):
    """torch.compile of each Timestral layer of the model (TB.TimestralLayer), for a GPU: the many small kernels of a
    layer fuse into few kernels. The numbers of a layer change less than its bf16 rounding. The first call of each
    kind of pass compiles it: about 1 minute for a run. Call it after make_teacher: a copy of a compiled layer runs
    the original layer. The compiled layers draw other dropout masks than the eager layers. A model in training has
    no gradient checkpoint: a compiled layer keeps the values for its backward in MEMORY_BUDGET of the memory that
    they take by default, and computes the others again. With dropout, it keeps all of them
    (DROPOUT_MEMORY_BUDGET). ``frozen``: the model only runs in eval mode (a head), with no dropout. One graph for
    each size of a pass."""
    layers = [m for m in model.modules() if isinstance(m, TB.TimestralLayer)]
    if not frozen and not hasattr(torch._functorch.config, "activation_memory_budget"):
        raise RuntimeError(f"torch {torch.__version__} has no setting "
                           "torch._functorch.config.activation_memory_budget: the compiled layers of a training need "
                           "it (MEMORY_BUDGET). Use a version of torch with this setting, or --compile false")
    # One compiled graph for each kind of pass: the encoder, the teacher, the forecaster, with or without the variate
    # attention, and the passes of a head. The default limit of 8 would run the next kinds without compile.
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    if not frozen:
        dropout = any(layer.p > 0 for layer in layers)
        torch._functorch.config.activation_memory_budget = DROPOUT_MEMORY_BUDGET if dropout else MEMORY_BUDGET
        model.checkpointing = False
    for layer in layers:
        layer.compile(dynamic=False)
    return model


def fuse_frozen(model, device):
    """The passes of a frozen backbone in eval mode (a head, a score): a Timestral backbone runs the time attention of
    kernels.attention (TimestralBackbone.fused) when the kernel can run there. In eval mode, a layer has no dropout and
    the encoder has no DropKey. The numbers change less than the rounding of the pass."""
    if isinstance(model, TimestralBackbone):
        model.fused = kernels.attention_available(torch.device(device), model.width // model.nhead)
    return model


def build_backbone(arch="ours", **config):
    """The backbone of an architecture: "ours" (Backbone) or "timestral" (TimestralBackbone)."""
    return TimestralBackbone(**config) if arch == "timestral" else Backbone(**config)


# ----------------------------------------------------------------------------- muP

HIDDEN, OUTPUT, INPUT, FIXED = "hidden", "output", "input", "fixed"
MUP_RULE, COMPLETEP_RULE, PAPER_RULE = "mup", "completep", "paper"   # the rules of mup_setup: 2 flags, our backbone
NORMS = (nn.LayerNorm, nn.RMSNorm, TB.RMSNorm)   # out of the blocks, their gains keep the AdamW epsilon (completep_eps)


def mup_rules(model, base, delta):
    """{name: (class, fan-in multiplier, the weight of a bias)} of each parameter. The class
    comes from the shapes at the base width and at 2 times the base width."""
    ref = [{n: tuple(p.shape) for n, p in m.named_parameters()} for m in (base, delta)]
    rules = OrderedDict()
    for mod_name, module in model.named_modules():
        for name, p in module.named_parameters(recurse=False):
            full = f"{mod_name}.{name}" if mod_name else name
            shapes = (tuple(p.shape), ref[0][full], ref[1][full])
            if isinstance(module, (nn.Linear, nn.Conv1d)) and name == "bias":
                w = module.weight
                m_in = math.prod(w.shape[1:]) / math.prod(ref[0][f"{mod_name}.weight"][1:])
                rules[full] = (mup_class(shapes, (0,), ()), m_in, f"{mod_name}.weight")
                continue
            if p.dim() < 2:
                out_dims, in_dims = tuple(range(p.dim())), ()
            elif isinstance(module, nn.Embedding):
                out_dims, in_dims = (1,), (0,)
            else:
                out_dims, in_dims = (0,), tuple(range(1, p.dim()))
            m_in = (math.prod(shapes[0][d] for d in in_dims) / math.prod(shapes[1][d] for d in in_dims)
                    if in_dims else 1.0)
            rules[full] = (mup_class(shapes, out_dims, in_dims), m_in, None)
    return rules


def mup_class(shapes, out_dims, in_dims):
    scales = lambda d: shapes[0][d] != shapes[1][d] or shapes[2][d] != shapes[1][d]
    out_scales, in_scales = any(scales(d) for d in out_dims), any(scales(d) for d in in_dims)
    if out_scales and in_scales:
        return HIDDEN
    return OUTPUT if in_scales else INPUT if out_scales else FIXED


def mup_stacks(model):
    """{the name prefix: the layers} of the 2 stacks of residual layers: the encoder and the forecaster."""
    return {"transformer.encoder_layers.": model.transformer.encoder_layers,
            "transformer.layers.": model.transformer.layers}


def mup_setup(model, config, base_width=64, base_layers=3, init_input=0.3, init_output=0.0, *, rule):
    """muP from a base model of the width ``base_width`` with ``base_layers`` layers in each stack. The rules:
    - MUP_RULE (--mup): the width rules of muP (Tensor Programs V, Adam) and the depth rule of Depth-muP (Yang, Yu, Zhu
      and Hayou, Tensor Programs VI, ICLR 2024, arXiv 2310.02244, Eq. 1 and Table 1 with Adam). A stack of L layers
      multiplies each residual branch (branch_factor) and the rate of each weight matrix of a branch (depth_rates) by
      sqrt(base_layers / L). The paper gives no depth rule of the init, the AdamW epsilon and the weight decay, and no
      depth rule of the biases, the norm gains and the depthwise conv: they keep their width rules.
    - COMPLETEP_RULE (--completep): CompleteP (Dey and others, "Don't be lazy: CompleteP enables compute-efficient deep
      transformers", arXiv 2505.01618, Table 1 with alpha = 1). Its init, rates and weight decays are those of the width
      rules, with no depth factor. Each residual branch gets base_layers / L, and each parameter the AdamW epsilon of
      completep_eps. Our backbone has no unembedding: h and f leave through an RMSNorm. Thus the output multiplier of
      Table 1 has no weight.
    - PAPER_RULE: the muP of the paper runs, our backbone. The width rules, and each residual branch times base_layers
      / L, the residual scale of CompleteP. The --mup of the code before the rules had it.
    The width rules give the init (mup_init), the attention logit scale (mup_scales), and the rate and the weight decay
    of each weight. Returns {name: (lr multiplier, weight decay multiplier, AdamW epsilon multiplier)} of each
    parameter."""
    if rule not in (MUP_RULE, COMPLETEP_RULE, PAPER_RULE):
        raise ValueError(f"rule {rule!r}: give {MUP_RULE!r}, {COMPLETEP_RULE!r} or {PAPER_RULE!r}")
    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        base = build_backbone(**dict(config, width=base_width))
        delta = build_backbone(**dict(config, width=2 * base_width))
    rules = mup_rules(model, base, delta)
    mup_init(model, rules, init_input, init_output)
    mup_scales(model, config, base_width, base_layers, rule)
    record_mup(model, dict(base_width=base_width, base_layers=base_layers, init_input=init_input,
                           init_output=init_output, rule=rule))
    rates = {name: ((1.0 / m_in, m_in) if kind in (HIDDEN, OUTPUT) and bias_of is None else (1.0, 1.0))
             for name, (kind, m_in, bias_of) in rules.items()}
    depth = depth_rates(model, base_layers) if rule == MUP_RULE else {}
    eps = completep_eps(model, rules, config["width"] / base_width, base_layers) if rule == COMPLETEP_RULE else {}
    return {name: (lr * depth.get(name, 1.0), decay, eps.get(name, 1.0)) for name, (lr, decay) in rates.items()}


def mup_init(model, rules, init_input, init_output):
    """The init of the width rules (mup_setup, with the classes of mup_rules). A bias gets sqrt(m) times its init, with
    m the fan-in factor of its weight. The output weights of the last layer of each stack get ``init_output`` times
    their init, and an output weight ``init_output`` / sqrt(m). An input weight out of the stacks gets ``init_input``
    times its init. A hidden weight keeps its init: its variance 1 / fan-in falls with the width."""
    stacks = mup_stacks(model)
    last = {f"{s}{len(layers) - 1}.{w}" for s, layers in stacks.items() if len(layers)
            for w in layers[-1].output_weights}
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, (kind, m_in, bias_of) in rules.items():
            if bias_of is not None:
                scale = math.sqrt(m_in)
            elif params[name].dim() < 2:
                scale = 1.0
            elif name in last or kind == OUTPUT:
                scale = init_output / math.sqrt(m_in) if kind == OUTPUT else init_output
            elif kind == HIDDEN:
                scale = 1.0
            elif kind == INPUT and not name.startswith(tuple(stacks)):
                scale = init_input
            else:
                scale = 1.0
            if scale != 1.0:
                params[name].mul_(scale)


def mup_scales(model, config, base_width, base_layers, rule):
    """Set the muP scales of each layer (mup_setup): the attention logit scale sqrt(base head size) / head size, and
    the residual branch scale of the rule (branch_factor). A scale of 1 / sqrt(head size) or 1 stays None."""
    hd, base_hd = config["width"] // config["heads"], base_width // config["heads"]
    for stack in mup_stacks(model).values():
        for layer in stack:
            layer.set_scales(attn_scale=math.sqrt(base_hd) / hd if hd != base_hd else None,
                             branch_scale=branch_factor(rule, base_layers, len(stack)))


def branch_factor(rule, base_layers, layers):
    """The factor of each residual branch of a stack of ``layers`` layers: sqrt(base_layers / layers) with MUP_RULE
    (Depth-muP), base_layers / layers with COMPLETEP_RULE and PAPER_RULE. None at the base depth."""
    if layers == base_layers:
        return None
    return math.sqrt(base_layers / layers) if rule == MUP_RULE else base_layers / layers


def depth_rates(model, base_layers):
    """{name: sqrt(base_layers / L)} of each weight matrix of a residual branch in a stack of L layers: the factor of
    its rate in Depth-muP with Adam (Tensor Programs VI, Table 1: eta / sqrt(L)). These matrices are the attention
    projections, the gate of the attention and the linear layers of the feed-forward net. A stack at the base depth
    keeps its rates."""
    return {prefix + name: math.sqrt(base_layers / len(layers))
            for prefix, layers in mup_stacks(model).items() if len(layers) != base_layers
            for name, p in layers.named_parameters() if p.dim() == 2}


def completep_eps(model, rules, m_n, base_layers):
    """{name: the factor of its AdamW epsilon} of CompleteP (mup_setup), with m_N = ``m_n`` the width over the base
    width, and m_L = L / ``base_layers`` in a stack of L layers. Table 1 gives 2 rows:
    - each parameter of a residual block: 1 / (m_N m_L). A weight matrix of a block takes its fan-in factor m (the
      factor of its rate) for m_N: our choice, as w3 of SwiGLU has m = 1,365 / 683 at 2 times the base width,
    - the embeddings and the unembedding: 1 / m_N. Our embeddings are the input weights of the patch embedding, the
      query token and the label tables. Our backbone has no unembedding.
    Our choices for the parameters out of the blocks that Table 1 does not name: a hidden weight (the hidden layer of
    the patch embedding) 1 / m, a bias the factor of its weight, and a norm 1."""
    stacks = {prefix: len(layers) / base_layers for prefix, layers in mup_stacks(model).items()}
    norms = {f"{mod_name}.{name}" for mod_name, module in model.named_modules() if isinstance(module, NORMS)
             for name, _ in module.named_parameters(recurse=False)}
    eps = {}
    for name, (kind, m_in, bias_of) in rules.items():
        m_l = next((m_l for prefix, m_l in stacks.items() if name.startswith(prefix)), None)
        if m_l is not None:
            eps[name] = 1.0 / ((m_in if kind == HIDDEN and bias_of is None else m_n) * m_l)
        elif bias_of is not None:
            eps[name] = eps[bias_of]
        elif name in norms:
            eps[name] = 1.0
        else:
            eps[name] = 1.0 / m_in if kind == HIDDEN else 1.0 / m_n
    return eps


MUP_RECORD = "mup_config"   # the buffer of the arguments of mup_setup: a save holds them, as arch_config


def record_mup(model, arguments):
    """Write the arguments of mup_setup in the buffer MUP_RECORD of the model."""
    model.register_buffer(MUP_RECORD, torch.tensor(list(json.dumps(arguments).encode()), dtype=torch.uint8))


def mup_of(state):
    """The arguments of mup_setup of a state dict (record_mup). None: no muP, or a save of the code before the
    record. A record with no rule comes from the code before the rules: old_rule gives its rule."""
    record = state.get(MUP_RECORD)
    if record is None:
        return None
    arguments = json.loads(bytes(record.tolist()).decode())
    return arguments if "rule" in arguments else {**arguments, "rule": old_rule(config_of(state), arguments)}


def old_rule(config, arguments):
    """The rule of the muP ``arguments`` of the code before the rules, for the model ``config`` (config_of). That code
    had the width rules and the residual scale base_layers / L: PAPER_RULE, which our backbone keeps. A Timestral
    backbone with the base depth in each stack has the model of MUP_RULE. At another depth, no flag gives its model:
    ValueError."""
    layers = (config["encoder_layers"], config["forecaster_layers"])
    if config.get("arch", "ours") == "ours":
        return PAPER_RULE
    if all(n in (0, arguments["base_layers"]) for n in layers):
        return MUP_RULE
    raise ValueError(f"the muP record {arguments} has no rule: it comes from the code before --mup and --completep. "
                     f"That code multiplied each residual branch by {arguments['base_layers']} / layers ({layers[0]} "
                     f"+ {layers[1]} layers) with the width rules of muP, and no flag gives this model. Use the code "
                     "of its run")


# ----------------------------------------------------------------------------- Moirai patch sizes

PATCH_SIZES = (8, 16, 32, 64, 128)
# The patch sizes that a series of each frequency class can take in training (uni2ts
# DefaultPatchSizeConstraints), and its one size at inference.
TRAIN_RANGE = {"S": (64, 128), "T": (32, 128), "H": (32, 64), "D": (16, 32), "B": (16, 32),
               "W": (16, 32), "M": (8, 32), "Q": (8, 8), "Y": (8, 8), None: (8, 128)}
INFERENCE_SIZE = {"S": 128, "T": 64, "H": 32, "D": 16, "B": 16, "W": 16, "M": 16, "Q": 8, "Y": 8}
BASE_CLASS = {"S": "S", "T": "T", "MIN": "T", "H": "H", "BH": "H", "D": "D", "B": "B", "C": "B",
              "W": "W", "M": "M", "SM": "M", "Q": "Q", "Y": "Y", "A": "Y"}


def frequency_class(freq):
    """The Moirai class of a frequency string ("15T", "W-SUN", "YE-DEC"), or None."""
    match = re.fullmatch(r"\s*\d*\s*([A-Za-z]+)(?:-\w+)?\s*", str(freq))
    if match is None or match.group(1) in ("ms", "us", "ns"):
        return None
    base = match.group(1).upper()
    for key in (base, base[:-1] if base[-1] in "SE" else None, base[1:],
                base[1:-1] if base[-1] in "SE" else None):
        if key in BASE_CLASS:
            return BASE_CLASS[key]
    return None


def train_sizes(freq):
    low, high = TRAIN_RANGE[frequency_class(freq)]
    return tuple(p for p in PATCH_SIZES if low <= p <= high)


# ----------------------------------------------------------------------------- a saved backbone

def config_of(state):
    """The arguments of build_backbone for a saved state dict (each save of the paper loads):
    the keys and the shapes give the width, the heads, the layers, the patch embedding, the
    convolution, the sphere, the normalisation, the patch sizes and the value heads. A save of
    TimestralBackbone holds its arguments."""
    if "arch_config" in state:
        return json.loads(bytes(state["arch_config"].tolist()).decode())
    keys = state.keys()
    count = lambda prefix: len({k[len(prefix):].split(".")[0] for k in keys if k.startswith(prefix)})
    width = state["transformer.encoder_layers.0.norm1.weight"].shape[0]
    conv = state.get("transformer.encoder_layers.0.depthwise_conv.conv.weight")
    sizes = sorted(int(k.split(".")[2]) for k in keys if k.startswith("encoder.encoders.") and k.endswith(
        ("gru.weight_ih_l0", "residual_layer.weight")))
    heads = [k for k in keys if k.startswith("value_heads.") and k.endswith(".weight")]
    return dict(width=width, heads=width // state["transformer.encoder_layers.0.q_norm.weight"].shape[0],
                encoder_layers=count("transformer.encoder_layers."),
                forecaster_layers=count("transformer.layers."),
                patch_embedding="gru" if any(".gru." in k for k in keys) else "timesfm",
                conv=0 if conv is None else conv.shape[-1], sphere="transformer.latent_sphere" in keys,
                norm="instance" if "rev_norm.mean_std_scaling" in keys else "ewma", patch_sizes=tuple(sizes),
                value_quantiles=state[heads[0]].shape[0] // int(heads[0].split(".")[1]) if heads else 0)


def load_backbone(path, device="cpu", dtype="fp32"):
    """A saved backbone, in eval mode. ``dtype``: the precision of its pass. The heads and the
    scores of the paper read fp32. fp16 runs the GRU, the attention, the feed-forward net and
    the convolution in fp16: the frozen pass of the head without attention. A save with the
    arguments of muP (MUP_RECORD) gets the muP scales of its training from them, with the rule of
    the save (mup_of)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = {k: v for k, v in state.items() if not k.startswith("channel_mixing_module.")}
    config, mup = config_of(state), mup_of(state)
    model = build_backbone(**config, dtype=dtype)
    for module in model.modules():
        if isinstance(module, GRUEncoder):
            module.dtype = dtype
    if mup is not None:   # the muP scales of the training, from the arguments of mup_setup
        mup_scales(model, config, mup["base_width"], mup["base_layers"], mup["rule"])
        record_mup(model, mup)
        state[MUP_RECORD] = getattr(model, MUP_RECORD)   # a record of the code before the rules gets its rule
    else:                 # no muP arguments: the scales of the float32 buffers
        for name, layer in model.named_modules():
            if isinstance(layer, (Layer, TB.TimestralLayer)):
                layer.set_scales(state.get(f"{name}.attn_logit_scale"),
                                 state.get(f"{name}.residual_branch_scale"))
    if any(k.startswith("teacher_") for k in state):
        model.make_teacher()
    model.load_state_dict(state)
    return model.to(device).eval()
