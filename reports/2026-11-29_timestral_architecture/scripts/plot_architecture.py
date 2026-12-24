"""Draw plots/architecture_side_by_side.png: Timestral-5M and the dark green model, with one row for each part.

    CHROME=<path of a headless Chrome> python3 plot_architecture.py

The parts of Timestral-5M come from the package `timestral` at a534bdbd (layers.py, model.py, scaler.py), with the
config.json of mistralai/Timestral-5M (revision bdd20cfc). Its window is the pretraining context of the Timestral report
(arXiv 2610.37585). The parts of the dark green model come from src/blocks.py, src/encoders.py, src/models.py and
src/norm.py at 038ea26c, with the flags of the run
g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_wu10k.
"""
from pathlib import Path

from svgkit import FILL, GHOST, MUTED, Svg

OUT = Path(__file__).resolve().parents[1] / "plots" / "architecture_side_by_side.png"
WIDTH, GAP, ONE, TWO = 2000, 20, 54, 82          # the figure width, the gap of the rows, a row of 1 line and of 2 lines
ATTENTION_PATH = {"x1": 125, "x2": 615}          # Timestral: the boxes next to the line of the gate
ATTENTION_MID, GATE_X = 370, 712

svg = Svg(WIDTH)


class Column:
    """One model: the x range of its boxes, the x of its residual line, and the last point of its main line."""

    def __init__(self, x1, x2, residual_x):
        self.x1, self.x2, self.residual_x, self.mid, self.tail = x1, x2, residual_x, (x1 + x2) / 2, None

    def connect(self, y, x=None, head=True):
        x = self.mid if x is None else x
        if self.tail:
            x0, y0 = self.tail
            elbow = [] if x0 == x else [(x0, (y0 + y) / 2), (x, (y0 + y) / 2)]
            svg.line([(x0, y0), *elbow, (x, y)], head=head)

    def box(self, y, h, kind, title, sub=(), x1=None, x2=None, **style):
        x1, x2 = x1 or self.x1, x2 or self.x2
        x = (x1 + x2) / 2
        self.connect(y, x)
        svg.box(x1, y, x2 - x1, h, kind, title, sub, **style)
        self.tail = (x, y + h)

    def none(self, y, h, x=None):
        """A part that this model does not have: the main line goes through a small dashed box."""
        x, mid = self.mid if x is None else x, y + h / 2
        self.connect(mid - 19, x, head=False)
        svg.rect(x - 52, mid - 19, 104, 38, "#FFFFFF", GHOST, rx=19, sw=1.6, dash="5 5")
        svg.text(x, mid + 8, "none", 23, color=GHOST, italic=True)
        self.tail = (x, mid + 19)

    def plus(self, y, start):
        """The end of a residual branch: the stream of before the branch, at `start`, is added."""
        self.connect(y - 20)
        svg.op(self.mid, y, "+")
        svg.dot(self.mid, start)
        edge = self.mid + (20 if self.residual_x > self.mid else -20)
        svg.line([(self.mid, start), (self.residual_x, start), (self.residual_x, y), (edge, y)], head=True)
        self.tail = (self.mid, y + 20)


LEFT, RIGHT = Column(125, 785, 85), Column(1215, 1875, 1915)


class Sheet:
    """The rows, from the top to the bottom. `y` is the top of the next row."""

    def __init__(self, y):
        self.y, self.stripe = y, 0

    def section(self, name):
        self.stripe, half = 0, 125 + len(name) * 2
        svg.line([(40, self.y), (1000 - half, self.y)], "#B5B5B5", 1.5, layer="bg")
        svg.line([(1000 + half, self.y), (WIDTH - 40, self.y)], "#B5B5B5", 1.5, layer="bg")
        svg.text(1000, self.y + 8, name, 24, True, color=MUTED)
        self.y += 34

    def row(self, label, h, left, right, sub=None):
        """A part of the 2 models. `left` and `right` are None, the arguments of `Column.box`, or a function."""
        self.stripe += 1
        if self.stripe % 2:
            svg.rect(40, self.y - GAP / 2, WIDTH - 80, h + GAP, "#F5F6F7", "none", rx=0, sw=0, layer="bg")
        mid = self.y + h / 2
        svg.text(1000, mid - 4 if sub else mid + 9, label, 26, True, max_width=360)
        if sub:
            svg.text(1000, mid + 24, sub, 21, color=MUTED, max_width=360)
        for column, spec in ((LEFT, left), (RIGHT, right)):
            if spec is None:
                column.none(self.y, h)
            elif callable(spec):
                spec(column, self.y, h)
            else:
                column.box(self.y, h, *spec)
        self.y += h + GAP


def two_paths(chain, skip):
    """A chain of layers next to one linear layer, then the sum of the 2 paths."""
    def draw(column, y, h):
        flip, skip_w, gap, body = column is RIGHT, 150, 18, h - 84
        skip_x = column.x1 if flip else column.x2 - skip_w
        chain_x = column.x1 + skip_w + 24 if flip else column.x1
        chain_w = column.x2 - column.x1 - skip_w - 24
        mid, skip_mid, top, sum_y = chain_x + chain_w / 2, skip_x + skip_w / 2, y + 26, y + h - 24
        column.connect(y + 6, head=False)
        svg.dot(column.mid, y + 6)
        for x in (mid, skip_mid):
            svg.line([(column.mid, y + 6), (x, y + 6), (x, top)], head=True)
            svg.line([(x, top + body), (x, sum_y), (column.mid + (20 if x > column.mid else -20), sum_y)], head=True)
        box_h = (body - gap * (len(chain) - 1)) / len(chain)
        for k, (title, sub) in enumerate(chain):
            box_y = top + k * (box_h + gap)
            if k:
                svg.line([(mid, box_y - gap), (mid, box_y)], head=True)
            svg.box(chain_x, box_y, chain_w, box_h, "lin", title, sub, size=25, sub_size=21)
        svg.rect(skip_x, top, skip_w, body, FILL["lin"])
        svg.text(skip_mid, top + body / 2 - 6, "Linear", 25, True)
        svg.text(skip_mid, top + body / 2 + 24, skip, 23)
        svg.op(column.mid, sum_y, "+")
        column.tail = (column.mid, sum_y + 20)
    return draw


def on_path(*spec):
    """A box of the attention path of Timestral."""
    return lambda column, y, h: column.box(y, h, *spec, **ATTENTION_PATH)


def none_on_path(column, y, h):
    column.none(y, h, ATTENTION_MID)


def sigmoid_gate(norm_bottom):
    """The gate of Timestral: the output of the norm (its bottom edge is at `norm_bottom`) multiplies the attention."""
    def draw(column, y, h):
        mid = y + h / 2
        column.connect(mid - 20, ATTENTION_MID)
        svg.op(ATTENTION_MID, mid, "×")
        svg.box(470, y, 315, h, "gate", "sigmoid", "Linear 192 → 192", size=26)
        svg.line([(470, mid), (ATTENTION_MID + 21, mid)], head=True)
        svg.dot(GATE_X, norm_bottom + 1)
        svg.line([(GATE_X, norm_bottom), (GATE_X, y)], head=True)
        column.tail = (ATTENTION_MID, mid + 20)
    return draw


def feed_forward(title):
    """The blue frame of a feed-forward, and the y of its 3 rows of boxes."""
    def frame(column, y, h):
        svg.rect(column.x1, y, column.x2 - column.x1, h, FILL["ffn"])
        column.connect(y)
        svg.text(column.mid, y + 36, title, 27, True, max_width=630)
        column.tail = (column.mid, y + h)
        return y + 62, y + 134, y + 204
    return frame


def swiglu(column, y, h):
    y1, y2, y3 = feed_forward("SwiGLU, hidden 512 = 2.67 × width")(column, y, h)
    w, a, b = 285, column.x1 + 30, column.x2 - 315
    for x in (a, b):
        svg.box(x, y1, w, 52, "data", "Linear 192 → 512", size=25)
    svg.box(b + 62, y2, w - 124, 50, "data", "SiLU", size=25)
    svg.line([(b + w / 2, y1 + 52), (b + w / 2, y2)], head=True, layer="box")
    svg.op(column.mid, y2 + 25, "×", fill=FILL["gate"])
    svg.line([(a + w / 2, y1 + 52), (a + w / 2, y2 + 25), (column.mid - 21, y2 + 25)], head=True, layer="box")
    svg.line([(b + 62, y2 + 25), (column.mid + 21, y2 + 25)], head=True, layer="box")
    svg.line([(column.mid, y2 + 45), (column.mid, y3)], head=True, layer="box")
    svg.box(column.mid - w / 2, y3, w, 52, "data", "Linear 512 → 192", size=25)


def gelu_mlp(column, y, h):
    y1, y2, y3 = feed_forward("MLP with GELU, hidden 1,280 = 4 × width")(column, y, h)
    x, w = column.mid - 160, 320
    svg.box(x, y1, w, 52, "data", "Linear 320 → 1,280", size=25)
    svg.box(x, y2, w, 50, "data", "GELU  (dropout 0.1)", size=25, bold=False)
    svg.box(x, y3, w, 52, "data", "Linear 1,280 → 320", size=25)
    svg.line([(column.mid, y1 + 52), (column.mid, y2)], head=True, layer="box")
    svg.line([(column.mid, y2 + 50), (column.mid, y3)], head=True, layer="box")


def forecast_head(column, y, h):
    """The forecast head of the dark green model: a separate network, trained on the frozen latents."""
    x, w = column.x1 + 60, column.x2 - column.x1 - 120
    column.connect(y)
    svg.rect(column.x1, y, column.x2 - column.x1, h - 10, "#FFFFFF", dash="9 6", sw=2.5)
    svg.text(column.mid, y + 38, "separate network, trained on the frozen model", 25, True, max_width=640)
    svg.box(x, y + 58, w, 80, "attn", "2 transformer layers", "LayerNorm first, 8 heads, GELU MLP 4 ×", size=25)
    svg.line([(column.mid, y + 138), (column.mid, y + 162)], head=True, layer="box")
    svg.box(x, y + 162, w, 62, "lin", "LayerNorm, then Linear 320 → 144", size=25)
    column.tail = (column.mid, y + h - 10)


def draw_header():
    for column, title, sub in ((LEFT, "Timestral-5M", "5.2 M weights  ·  width 192  ·  8 blocks"),
                               (RIGHT, "Contrastive forecasting, dark green", "15.5 M weights  ·  width 320  ·  6 + 6 blocks")):
        svg.text(column.mid, 62, title, 42, True, max_width=760)
        svg.text(column.mid, 104, sub, 27, color=MUTED)


def draw_input(sheet):
    sheet.section("INPUT")
    sheet.row("Window", ONE, ("data", "8,192 values = 256 patches of 32"), ("data", "1,024 values = 64 patches of 16"))
    sheet.row("Norm of the values", TWO,
              ("norm", "Causal mean and std, then asinh", "all the values so far, one pair for each patch"),
              ("norm", "Moving mean and std (EWMA)", "span 128, one pair for each value, no asinh"))
    sheet.row("Numbers of a patch", TWO, ("data", "64 numbers", "32 values + 32 missing-value flags"),
              ("data", "22 numbers", "16 values + 3 frequency + 3 seasonality"))


def draw_embedding(sheet):
    sheet.y += 10
    sheet.section("PATCH EMBEDDING")
    sheet.row("Network", 262,
              two_paths([("Linear 64 → 768", ()), ("SiLU", ()), ("Linear 768 → 192", ())], "64 → 192"),
              two_paths([("GRU, 2 layers, 2 directions × 128", "reads the 22 numbers one by one"),
                         ("Linear 256 → 320", ())], "22 → 320"), sub="plus a linear skip path")
    sheet.row("Norm of the token", TWO, None,
              ("norm", "LayerNorm, then sphere", "sphere: each token gets the length √320, no weights"))


def draw_attention(sheet, start):
    """The attention branch of the block, from `start` to its sum."""
    sheet.row("Convolution", TWO, None,
              ("conv", "Depthwise causal conv, kernel 3", "patches t, t−1, t−2; attention branch only"))
    norm_bottom = sheet.y + ONE
    sheet.row("Norm before attention", ONE, ("norm", "RMSNorm"), ("norm", "LayerNorm (no bias)"))
    LEFT.tail = (ATTENTION_MID, LEFT.tail[1])
    sheet.row("Q, K, V", ONE, on_path("attn", "Linear 192 → 3 × 192"), ("attn", "Linear 320 → 3 × 320"))
    sheet.row("Position", ONE, on_path("attn", "RoPE (θ 10,000), 32 of 64 dims"), None, sub="of Q and K")
    sheet.row("Norm of Q and K", ONE, none_on_path, ("norm", "RMSNorm, on each head"))
    sheet.row("Causal attention", 108, on_path("attn", "3 heads × 64", "logit scale 1 / √64 = 0.125"),
              ("attn", "8 heads × 40", ["logit scale √8 / 40 = 0.071 (muP)", "dropout 0.1; DropKey 0.7 in the encoder"]))
    sheet.row("Gate", TWO, sigmoid_gate(norm_bottom), None)
    sheet.row("Output projection", ONE, on_path("attn", "Linear 192 → 192"), ("attn", "Linear 320 → 320"))
    sheet.row("Norm of the output", ONE, none_on_path, ("norm", "RMSNorm"))
    sheet.row("Dropout, factor", ONE, none_on_path, ("gate", "dropout 0.1, then × 0.5"))
    for column in (LEFT, RIGHT):
        column.plus(sheet.y + 22, start)
    sheet.y += 72


def draw_feed_forward(sheet):
    """The variate attention of Timestral, then the feed-forward branch of the block."""
    sheet.row("Variate attention", TWO + 10, ("attn", "Blocks 4 and 8 only", "RMSNorm → attention, no RoPE → gate → +"),
              None, sub="between the variates of a series")
    start = sheet.y - 6
    for column in (LEFT, RIGHT):
        column.connect(start, head=False)
        column.tail = (column.mid, start)
    sheet.y += 14
    sheet.row("Norm before feed-forward", ONE, ("norm", "RMSNorm"), ("norm", "LayerNorm (no bias)"))
    sheet.row("Feed-forward", 274, swiglu, gelu_mlp, sub="8 d² weights on both sides")
    sheet.row("Dropout, factor", ONE, None, ("gate", "dropout 0.1, then × 0.5"))
    for column in (LEFT, RIGHT):
        column.plus(sheet.y + 22, start)
    sheet.y += 68


def draw_block(sheet):
    sheet.y += 10
    sheet.section("BLOCK")
    sheet.y += 34
    top, start = sheet.y - 44, sheet.y - 14
    for column in (LEFT, RIGHT):
        column.connect(start, head=False)
        column.tail = (column.mid, start)
    draw_attention(sheet, start)
    draw_feed_forward(sheet)
    for x, tag, w in ((50, "× 8 blocks", 180), (1185, "× 6 encoder, × 6 forecaster", 318)):
        svg.rect(x, top, 765, sheet.y - 10 - top, "none", "#333333", rx=18, sw=3, layer="bg")
        svg.rect(x + 24, top - 21, w, 42, "#333333", "#333333", rx=21)
        svg.text(x + 24 + w / 2, top + 8, tag, 23, True, color="#FFFFFF", max_width=w - 14)


def draw_output(sheet):
    sheet.y += 30
    sheet.section("OUTPUT")
    sheet.row("Last norm", TWO, ("norm", "RMSNorm", "learned scale"),
              ("norm", "sphere √320", "after the encoder, and after the forecaster"))
    sheet.row("Head", 262, two_paths([("Linear 192 → 768", ()), ("SiLU", ()), ("Linear 768 → 672", ())], "192 → 672"),
              forecast_head, sub="left: trained with the model")
    sheet.row("Forecast of a token", TWO, ("data", "21 quantiles × 32 values", "cannot cross: softplus, then cumulative sum"),
              ("data", "9 quantiles × 16 values", "no constraint between the quantiles"))


def draw_legend(y):
    x = 190
    for kind, name in (("norm", "normalisation"), ("attn", "attention"), ("ffn", "feed-forward"), ("conv", "convolution"),
                       ("gate", "multiplication: gate or factor"), ("lin", "other layer")):
        svg.rect(x, y, 44, 30, FILL[kind], rx=6)
        svg.text(x + 56, y + 23, name, 24, anchor="start")
        x += 104 + 12 * len(name)


def main():
    sheet = Sheet(150)
    draw_header()
    for draw in (draw_input, draw_embedding, draw_block, draw_output):
        draw(sheet)
    draw_legend(sheet.y + 6)
    svg.render(sheet.y + 60, OUT)


if __name__ == "__main__":
    main()
