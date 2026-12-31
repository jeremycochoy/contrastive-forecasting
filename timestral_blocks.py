"""The blocks of the Timestral backbone, copied from the code of Timestral.

The sources: the released package `timestral` (github.com/mistralai/timestral at a534bdbd), and the repository
jeremycochoy/timestral-reproduction at 7b6bfa2 for the conv of our model in a Timestral block (`conv.py`) and for the
forecast blocks of the training (`dhf.py`). Each block names its source. A block reads one row for each channel of
each window, [N, S, H] with S tokens.

- The input block is in model.py (`CausalNorm`, `PatchEmbedding`).
- A layer: RMSNorm, the conv of our model (kernel 3) on the input of the time attention, RoPE on half of the head
  dimensions, a causal attention with a sigmoid gate, the variate attention in each fourth block, RMSNorm, then a
  SwiGLU feed-forward net (`TimestralLayer`).
- The query tokens: one learned vector. A query token gives the forecast of the latent of its patch. In training,
  random forecast blocks of 1 to K patches tile the window (`sample_blocks`, `dhf_mask`).
- The quantiles: the 21 levels of Timestral-5M, which cannot cross (`monotone_quantiles`).
"""
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import kernels

# config.json of mistralai/Timestral-5M: the quantile levels, the width factor of the quantiles, the norms, RoPE.
QUANTILES = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9,
             0.95, 0.99)
QUANTILE_WIDTH = 3.0
MIN_SCALE = 1e-6               # the floor of the standard deviation of the input block
NORM_EPS = 1e-6                # the epsilon of RMSNorm
ROPE_THETA, ROPE_SHARE = 10000.0, 0.5   # RoPE turns this share of the dimensions of each head
HEAD_SIZE = 64                 # the head size of Timestral-5M (192 / 3). A model of a different width keeps it.
VARIATE_EVERY = 4              # blocks 4 and 8 of Timestral-5M have the variate attention


# ----------------------------------------------------------------------------- the layer

class RMSNorm(nn.Module):
    """The RMSNorm of Timestral, with a learned scale (timestral layers.py, RMSNorm)."""

    def __init__(self, dim, eps=NORM_EPS):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.scale


class Rotary(nn.Module):
    """RoPE that turns a part of each head: the first ROPE_SHARE of the frequencies of a head turn, the others have
    the frequency 0 (timestral layers.py, SinCosRoPE)."""

    def __init__(self, head_dim, base=ROPE_THETA, share=ROPE_SHARE):
        super().__init__()
        rotary = int(head_dim * share)
        if rotary < 2 or rotary % 2:
            raise ValueError(f"RoPE needs an even count of turned dimensions: head size {head_dim}")
        inv_freq = torch.zeros(head_dim // 2)
        idx = torch.arange(0, rotary, 2, dtype=torch.float32)
        inv_freq[:rotary // 2] = 1.0 / (base ** (idx / rotary))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def tables(self, positions):
        """(cos, sin), each [S, head_dim] in float32, for the integer positions [S]."""
        freqs = positions.to(self.inv_freq.device).float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()


def rotate(x, cos, sin):
    """x [N, S, heads, head_dim] turned by RoPE (timestral layers.py, _apply_rotary and _rotate_half)."""
    half = x.shape[-1] // 2
    turned = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    cos, sin = cos[None, :, None].to(x.dtype), sin[None, :, None].to(x.dtype)
    return x * cos + turned * sin


class Attention(nn.Module):
    """The attention of Timestral with the sigmoid gate (timestral layers.py, Attention). The time attention reads
    the keys of its mask, with RoPE. The variate attention reads the rows of the same series, at the same token,
    with no RoPE. With no variate mask, each channel of our rows is a series of its own (to_rows of
    timestral-reproduction), thus a variate attention reads its own row: its output is the gated value of the token.
    With a variate mask (--covariates, ``variate_mask``), it reads the rows of the mask. ``qk_norm``: our RMSNorm of
    Q and K on each head. With the Intervals of the mask, the time attention runs kernels.attention, with its
    dropout of the weights, else scaled_dot_product_attention."""

    def __init__(self, width, heads, is_time=True, qk_norm=False):
        super().__init__()
        self.heads, self.is_time = heads, is_time
        self.wQKV = nn.Linear(width, 3 * width, bias=False)
        self.wO = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(width, width, bias=False)
        self.q_norm = nn.RMSNorm(width // heads) if qk_norm else None
        self.k_norm = nn.RMSNorm(width // heads) if qk_norm else None

    def forward(self, x, mask, cos, sin, scale=None, dropout=0.0, skip=0):
        """x [N, S, H], mask (True: can read) -> [N, S, H]. The time attention: mask [N, S, S], or its Intervals. The
        variate attention: mask [S, N, N] (variate_mask), or None. The layout of wQKV is (q k v, head size, heads), as
        in the weights of Timestral. ``skip``: the first tokens of the time attention with no output. They give their
        keys and their values only, and the output is [N, S - skip, H]."""
        N, S, width = x.shape
        q, k, v = self.wQKV(x).reshape(N, S, 3, width // self.heads, self.heads).permute(2, 0, 1, 4, 3).unbind(0)
        if not self.is_time and mask is None:
            out = v.reshape(N, S, width)
        elif not self.is_time:   # over the rows at each token: [S, heads, N, head size]
            q, k, v = (t.permute(1, 2, 0, 3).contiguous() for t in (q, k, v))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None], dropout_p=dropout, scale=scale)
            out = out.permute(2, 0, 1, 3).reshape(N, S, width)
        else:
            # A stride of 1 on the head size, as in Timestral (layers.py, Attention._qkv): the fused kernels of
            # scaled_dot_product_attention need it. Without it, the math kernel runs and keeps the attention weights.
            q, k, v = q[:, skip:].contiguous(), k.contiguous(), v.contiguous()
            if self.q_norm is not None:
                q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
            q, k = rotate(q, cos[skip:], sin[skip:]), rotate(k, cos, sin)
            if isinstance(mask, Intervals):
                out = kernels.attention(q, k, v, *mask, scale, dropout)
            else:
                out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                                     attn_mask=mask[:, None, skip:], dropout_p=dropout, scale=scale)
                out = out.transpose(1, 2)
            out, x = out.reshape(N, S - skip, width), x[:, skip:]
        return self.wO(out * self.gate(x).sigmoid())


class SwiGLU(nn.Module):
    """w3(gate * silu(up)) with one input projection w12 (timestral layers.py, FusedSwiGLU). ``dropout``: our dropout
    in the feed-forward net."""

    def __init__(self, width, hidden, dropout=0.0):
        super().__init__()
        self.w12 = nn.Linear(width, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, width, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate, up = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.dropout(gate * F.silu(up)))


class GeluMLP(nn.Module):
    """The feed-forward net of our model: GELU, 4 times the width, dropout in it."""

    def __init__(self, width, dropout=0.0):
        super().__init__()
        self.linear1 = nn.Linear(width, 4 * width, bias=False)
        self.linear2 = nn.Linear(4 * width, width, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))


class TimestralLayer(nn.Module):
    """A block of Timestral (timestral layers.py, TransformerBlock) with the conv of our model on the input of the time
    attention (timestral-reproduction conv.py, ConvBlock). The time attention, the variate attention when the block has
    it, then the feed-forward net: each one a pre-norm residual branch. The residual stream is fp32, and the attention,
    the feed-forward net and the gate run in ``dtype``.

    The flags of our blocks: ``qk_norm``, ``attn_out_norm`` (RMSNorm of the output of the time attention),
    ``block_norm`` "layer" (LayerNorm without bias in place of RMSNorm), ``ffn`` "gelu", ``dropout``. muP sets
    ``attn_scale`` and ``branch_scale`` (None: no muP)."""

    def __init__(self, width, heads, variate=False, conv=3, dropout=0.0, dtype="bf16", qk_norm=False,
                 attn_out_norm=False, block_norm="rms", ffn="swiglu"):
        super().__init__()
        norm = (lambda: RMSNorm(width)) if block_norm == "rms" else (lambda: nn.LayerNorm(width, bias=False))
        self.dtype, self.p = dtype, dropout
        self.attn_scale = self.branch_scale = None
        self.attn_norms = nn.ModuleList([norm() for _ in range(1 + variate)])
        self.attns = nn.ModuleList([Attention(width, heads, True, qk_norm)]
                                   + ([Attention(width, heads, False)] if variate else []))
        self.mlp_norm = norm()
        self.mlp = SwiGLU(width, round(8 * width / 3), dropout) if ffn == "swiglu" else GeluMLP(width, dropout)
        self.attn_out_rms = nn.RMSNorm(width) if attn_out_norm else None
        self.time_conv = nn.Conv1d(width, width, conv, groups=width, bias=False) if conv else None
        self.dropout = nn.Dropout(dropout)
        self.output_weights = ([f"attns.{i}.wO.weight" for i in range(len(self.attns))]
                               + ["mlp.w3.weight" if ffn == "swiglu" else "mlp.linear2.weight"])

    def set_scales(self, attn_scale=None, branch_scale=None):
        """The muP scales. They are buffers, so a save holds them."""
        device = self.attns[0].wQKV.weight.device
        if attn_scale is not None:
            self.register_buffer("attn_logit_scale", torch.tensor(float(attn_scale), device=device))
            self.attn_scale = float(attn_scale)
        if branch_scale is not None:
            self.register_buffer("residual_branch_scale", torch.tensor(float(branch_scale), device=device))
            self.branch_scale = float(branch_scale)

    def branch(self, out):
        out = self.dropout(out)
        return out if self.branch_scale is None else out * self.branch_scale

    def forward(self, x, mask, cos, sin, n_ctx=None, variate_mask=None, queries_only=False):
        """x [N, S, H], mask [N, S, S] or its Intervals. The first ``n_ctx`` tokens are the context stream, the others
        the query stream (None: all are context). ``variate_mask`` [S, N, N] (variate_mask): the rows that the variate
        attention reads at each token. None: each row is a series of its own. ``queries_only``: the output is that of
        the query stream, [N, S - n_ctx, H]. The context tokens then give only the keys and the values that the query
        tokens read."""
        skip = n_ctx if queries_only else 0
        with torch.amp.autocast("cuda", enabled=False):
            x = x.float()
            for norm, attn in zip(self.attn_norms, self.attns):
                y = x
                if attn.is_time and self.time_conv is not None:
                    y = masked_conv(x, self.time_conv.weight.float(), mask, n_ctx)
                with autocast(self.dtype):
                    out = attn(norm(y), mask if attn.is_time else variate_mask, cos, sin, self.attn_scale,
                               self.p if self.training else 0.0, skip if attn.is_time else 0)
                if attn.is_time and skip:      # the next branches read the query stream only
                    x, variate_mask = x[:, skip:], None if variate_mask is None else variate_mask[skip:]
                out = out.float()
                if attn.is_time and self.attn_out_rms is not None:
                    out = self.attn_out_rms(out)
                x = x + self.branch(out)
            y = self.mlp_norm(x)
            with autocast(self.dtype):
                y = self.mlp(y)
            return x + self.branch(y.float())


def autocast(dtype):
    """The precision of a part of a layer: fp32, or the autocast to fp16 or bf16."""
    if dtype == "fp32":
        return torch.amp.autocast("cuda", enabled=False)
    return torch.amp.autocast("cuda", dtype={"fp16": torch.float16, "bf16": torch.bfloat16}[dtype], enabled=True)


# ----------------------------------------------------------------------------- the conv of our model in the streams

def diagonal_below(mask, lag):
    """[N, S]: mask[:, t, t - lag] of a [N, S, S] mask, and False for the first ``lag`` tokens."""
    out = mask.new_zeros(mask.shape[:2])
    if lag < mask.shape[-1]:
        out[:, lag:] = mask.diagonal(offset=-lag, dim1=-2, dim2=-1)
    return out


def lag_mask(mask, n_ctx, lag):
    """[N, S]: True where token t can read the token t - ``lag`` of its own stream (timestral-reproduction conv.py,
    lag_mask). ``mask`` [N, S, S], or its Intervals. A context token of the Intervals also reads its context keys
    first .. c_end - 1: a blank latent of roll_out reads the keys before it (intervals)."""
    if isinstance(mask, Intervals):
        t = torch.arange(mask.start.shape[1], device=mask.start.device)[None]
        blank = (t < mask.n_ctx) & (t - lag >= mask.first[:, None]) & (t - lag < mask.c_end)
        return (t - lag >= mask.start) | blank
    if n_ctx is None or n_ctx == mask.shape[-1]:
        return diagonal_below(mask, lag)
    return torch.cat([diagonal_below(mask[:, :n_ctx, :n_ctx], lag), diagonal_below(mask[:, n_ctx:, n_ctx:], lag)],
                     dim=-1)


def masked_conv(x, weight, mask, n_ctx=None):
    """The depthwise causal conv of our model on [N, S, H], with the [H, 1, K] weight of nn.Conv1d: the tap of the
    token t - k has the weight weight[:, 0, K - 1 - k]. A tap reads 0 where the attention of token t cannot read that
    token of its stream (timestral-reproduction conv.py, causal_conv). Thus a context token reads no left padding,
    and a query token reads only the query tokens of its block."""
    kernel = weight.shape[-1]
    out = x * weight[:, 0, kernel - 1]
    for lag in range(1, kernel):
        before = F.pad(x, (0, 0, lag, 0))[:, :x.shape[1]]
        out = out + before * lag_mask(mask, n_ctx, lag)[..., None] * weight[:, 0, kernel - 1 - lag]
    return out


# ----------------------------------------------------------------------------- the masks and the forecast blocks

# The roles of the rows of --covariates (timestral model.py): a target, or a past covariate. data.py gives them.
ROLE_TARGET, ROLE_PAST_COV = 0, 1


def variate_firewall(roles):
    """[N, N]: True where the row of the query may not read the row of the key: a past covariate row reads no target
    row (timestral masks.py, variate_firewall with target_rows). ``roles`` [N]."""
    target = roles == ROLE_TARGET
    return ~target[:, None] & target[None, :]


def variate_mask(group_ids, roles, valid, n_query=0, query_keys=None):
    """[T + n_query, N, N]: True where the row of the query can read the row of the key at a token. A row reads the
    rows of its series (``group_ids`` [N]), behind the firewall (``roles`` [N]). At a context token, the key row must
    be a valid key (``valid`` [N, T]). At a query token, the key row must be in ``query_keys`` [N, n_query]
    (reading_queries), or each row with None. The diagonal is always open (timestral masks.py,
    build_two_stream_variate_mask). The mask is contiguous: with other strides, scaled_dot_product_attention runs no
    fused kernel on a GPU. Its math kernel then makes float32 products and keeps the attention weights."""
    N = valid.shape[0]
    allowed = (group_ids[:, None] == group_ids[None, :]) & ~variate_firewall(roles)
    query_keys = valid.new_ones(N, n_query) if query_keys is None else query_keys
    keys = torch.cat([valid, query_keys], dim=1).transpose(0, 1)
    eye = torch.eye(N, dtype=torch.bool, device=valid.device)
    return ((allowed[None] & keys[:, None, :]) | eye[None]).contiguous()


def reading_queries(anchor, active, valid):
    """[N, T]: the query tokens in a block (``active``) that read a valid key of their row before their block
    (``anchor``, ``valid`` [N, T]). With --covariates, a row that starts after its series has query tokens that read
    no real value: no context, and a past covariate reads no target. forecast_query is 0 at init, thus such a token
    stays 0, and each RMSNorm of 0 multiplies its gradient by 1 / sqrt(NORM_EPS). Thus no loss and no variate
    attention reads it (contrastive-forecasting#513, an inf AdamW state of forecast_query). Only the rules before
    #518 apply it (model.TimestralBackbone ``missing`` "zeros"): the rules of Timestral keep such a token active."""
    before = torch.cat([valid.new_zeros(valid.shape[0], 1), valid[:, :-1]], dim=1).cummax(dim=1).values
    return active & before.gather(1, anchor)


def key_validity(pad):
    """[N, T]: a patch is a key from the first patch with an observed value on (timestral masks.py,
    compute_enc_key_validity with attend_missing_patches). ``pad`` [N, T]: the patches with no observed value
    (model.patch_padding)."""
    return (~pad).cummax(dim=-1).values


def context_mask(valid):
    """[N, T, T]: causal over the valid keys, the diagonal always open (timestral masks.py, enc_causal_mask)."""
    T = valid.shape[-1]
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=valid.device))
    return (causal[None] & valid[:, None, :]) | torch.eye(T, dtype=torch.bool, device=valid.device)[None]


def dhf_mask(anchor, active, valid):
    """[N, 2T, 2T]: the T context tokens, then the T query tokens. A context token reads the context mask. A query
    token reads the valid context tokens before its block, and the query tokens of its block up to itself
    (timestral-reproduction dhf.py, build_dhf_time_mask). ``anchor``: the first patch of the block of each query.
    ``active``: the queries in a block."""
    N, T = active.shape
    j = torch.arange(T, device=active.device).view(1, 1, T)
    eye = torch.eye(T, dtype=torch.bool, device=active.device)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=active.device))
    query_ctx = active[:, :, None] & (j < anchor[:, :, None]) & valid[:, None, :]
    same = anchor[:, :, None] == anchor[:, None, :]
    query_query = (same & causal[None] & active[:, :, None] & active[:, None, :]) | eye[None]
    top = torch.cat([context_mask(valid), torch.zeros(N, T, T, dtype=torch.bool, device=active.device)], dim=2)
    return torch.cat([top, torch.cat([query_ctx, query_query], dim=2)], dim=1)


class Intervals(NamedTuple):
    """A time mask of N rows of S tokens as intervals of keys, for kernels.attention: the first ``n_ctx`` tokens are the
    context stream, the others the query stream. Token i of row n reads the context keys first_n .. c_end_i - 1, then
    the keys start_i .. i of its own stream (``intervals``)."""
    start: torch.Tensor      # [N, S]
    first: torch.Tensor      # [N]
    c_end: torch.Tensor      # [N, S]: 0 for a context token before the end of the keys
    reach: torch.Tensor      # []: the longest interval start_i .. i of a query token
    n_ctx: int


def key_run(valid):
    """(first, end), each [N, 1]: the keys first .. end - 1 of each row of ``valid`` [N, T], one run of patches. A row
    with no key gives first = end = T."""
    first = (~valid.cummax(dim=1).values).sum(dim=1, keepdim=True)
    return first, first + valid.sum(dim=1, keepdim=True)


def intervals(valid, anchor=None, active=None):
    """The Intervals of context_mask(valid), or of dhf_mask(anchor, active, valid). ``valid`` [N, T]: the keys, one run
    of patches in each row (key_run). The keys go from the first real patch of a row on (key_validity). In roll_out,
    the keys of a past covariate row stop at its blank latents after the context. A blank latent reads the keys, then
    itself. The backward kernel of kernels.attention takes no blank latent, thus only a pass with no gradient can have
    one."""
    N, T = valid.shape
    i = torch.arange(T, device=valid.device)[None]
    first, end = key_run(valid)
    blank = i >= end
    start, c_end, reach = torch.where(blank, i, torch.minimum(first, i)), torch.where(blank, end, 0), first.new_ones(())
    if anchor is not None:
        block = torch.where(active, anchor.clamp(min=0), i)      # a query in no block reads itself only
        start = torch.cat([start, T + block], dim=1)
        c_end = torch.cat([c_end, torch.where(active, torch.minimum(anchor.clamp(min=0), end), 0)], dim=1)
        reach = (i - block).max() + 1
    return Intervals(start.int(), first[:, 0].int(), c_end.int(), reach.int(), T)


def forecast_mask(valid, k):
    """[N, L + k, L + k]: L context tokens, then k query tokens that read each valid context token and the query
    tokens before them (timestral masks.py, build_forecast_time_mask)."""
    N, L = valid.shape
    top = torch.cat([context_mask(valid), torch.zeros(N, L, k, dtype=torch.bool, device=valid.device)], dim=2)
    causal = torch.tril(torch.ones(k, k, dtype=torch.bool, device=valid.device))[None].expand(N, k, k)
    return torch.cat([top, torch.cat([valid[:, None, :].expand(N, k, L), causal], dim=2)], dim=1)


def forecast_intervals(valid, k):
    """The Intervals of forecast_mask(valid, k): each query token reads the valid context keys, then the query tokens
    from the first one to itself. ``valid``: as in intervals. For a pass with no gradient only: the backward kernel of
    kernels.attention reads the keys of the masks of a training."""
    N, L = valid.shape
    ctx, end = intervals(valid), key_run(valid)[1].int()
    queries = ctx.start.new_full((N, k), L)
    return Intervals(torch.cat([ctx.start, queries], dim=1), ctx.first, torch.cat([ctx.c_end, end.expand(N, k)], dim=1),
                     ctx.reach.new_full((), k), L)


def first_real(pad):
    """[N]: the first patch of each row with an observed value, 0 for a row of padding only. ``pad`` [N, T]."""
    return (~pad).float().argmax(dim=1)


def sample_blocks(start, T, K, generator=None):
    """(anchor, active), each [N, T]: forecast blocks of 1 to K patches, each length uniform, that tile the patches
    ``start`` .. T - 1 of each row. A patch before ``start`` is in no block and has the anchor 0
    (timestral-reproduction dhf.py, sample_block_anchors). The draw is on the CPU. The output is on the device of
    ``start``: a start on a GPU makes the CPU wait for the GPU."""
    N, p, first = start.shape[0], torch.arange(T), start.cpu()
    lengths = torch.randint(1, K + 1, (N, T), generator=generator)
    starts = first[:, None] + lengths.cumsum(-1) - lengths
    is_start = torch.zeros(N, T + 1, dtype=torch.bool)
    is_start.scatter_(1, starts.clamp(max=T), True)
    anchor = torch.where(is_start[:, :T], p, -1).cummax(dim=-1).values
    active = p[None] >= first[:, None]
    return torch.where(active, anchor, 0).to(start.device), active.to(start.device)


def unit_blocks(start, T):
    """(anchor, active), each [N, T]: the blocks of sample_blocks with K = 1, with no random draw. Each patch from
    ``start`` on is a block of its own, thus its query token forecasts it from all the patches before it."""
    p, first = torch.arange(T), start.cpu()
    active = p[None] >= first[:, None]
    return torch.where(active, p, 0).to(start.device), active.to(start.device)


def shifted_blocks(N, T, K, shift, device=None):
    """(anchor, active), each [N, T]: blocks of K patches that start at each patch p with p = shift (mod K). Each
    query is in a block."""
    p = torch.arange(T, device=device)
    anchor = (p - (p - shift) % K)[None].expand(N, T)
    return anchor, torch.ones(N, T, dtype=torch.bool, device=device)


# ----------------------------------------------------------------------------- the quantiles

def quantile_gaps(levels=QUANTILES):
    """[the gap of each level to the level next to it toward the median]: 0 at the median."""
    m = levels.index(0.5)
    gaps = [0.0] * len(levels)
    for i in range(m + 1, len(levels)):
        gaps[i] = levels[i] - levels[i - 1]
    for i in range(m):
        gaps[i] = levels[i + 1] - levels[i]
    return gaps


def monotone_quantiles(raw, levels=QUANTILES, width=QUANTILE_WIDTH, gaps=None):
    """Quantiles that cannot cross, along the last axis of ``raw``. The median is free. Each other level is the level
    before it toward the median, plus or minus width * (the gap of the 2 levels) * softplus(raw) (timestral
    model.py, monotone_quantiles). ``gaps``: quantile_gaps(levels) as a float64 tensor (a buffer of a head), else the
    pass makes it."""
    m = levels.index(0.5)
    gaps = (torch.tensor(quantile_gaps(levels), device=raw.device, dtype=raw.dtype) if gaps is None
            else gaps.to(raw.dtype))
    inc = width * gaps * F.softplus(raw)
    median = raw[..., m:m + 1]
    up = torch.cumsum(inc[..., m + 1:], dim=-1)
    down = torch.flip(torch.cumsum(torch.flip(inc[..., :m], dims=[-1]), dim=-1), dims=[-1])
    big = torch.finfo(raw.dtype).max
    return torch.cat([median - down, median, median + up], dim=-1).clamp(min=-big, max=big)
