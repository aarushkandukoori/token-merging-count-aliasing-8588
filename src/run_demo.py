"""Toy illustration on synthetic data: temporal token merging vs self-similarity counting.

Inspired by Gupta et al., Every Token Counts: A Self-Similarity based Framework for
Counting in Video-LLMs (arXiv:2612.28588).

This is NOT the method from that paper. It is a small, self-contained diagnostic.
Each synthetic "video" is a sequence of frame tokens with a repeated motion of known
period P. Tokens are merged by averaging k neighboring frames (a simple stand-in for
token reduction, chosen by this toy). A repetition count is then read from the
self-similarity matrix of the merged tokens. The sweep over (P, k) shows where the
count survives merging and where it breaks. All data are generated here with fixed
seeds. Nothing here reproduces or tests any published number.

Python 3 standard library only (no numpy or matplotlib needed). The figure is written
by a tiny built-in PNG rasterizer.

Run from the repo root:  python3 src/run_demo.py
"""
import json
import math
import pathlib
import random
import struct
import zlib
from operator import mul

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"

# Toy settings (all chosen for this illustration only).
SEED = 0
T_FRAMES = 240          # frames per synthetic video
DIM = 64                # token dimension
NOISE = 0.1             # per-dimension Gaussian noise on each frame token
JITTER = 0.10           # relative speed jitter of the repeated motion
SMOOTH = 15             # moving-average window for the speed jitter, in frames
PERIODS = [6, 8, 10, 12, 14, 16, 20, 24]   # true repetition periods, in frames
MERGES = [1, 2, 3, 4, 6, 8, 12, 16]        # merge factors k, frames per token
TRIALS = 20             # videos per period
PEAK_MIN = 0.2          # minimum self-similarity peak height to accept a period


# ---------------------------------------------------------------------------
# Synthetic data, merging, and counting
# ---------------------------------------------------------------------------

def orthonormal_vectors(rng, count):
    """Gram-Schmidt on `count` random Gaussian vectors of length DIM."""
    basis = []
    for _ in range(count):
        w = [rng.gauss(0.0, 1.0) for _ in range(DIM)]
        for b in basis:
            d = sum(map(mul, w, b))
            w = [wi - d * bi for wi, bi in zip(w, b)]
        norm = math.sqrt(sum(x * x for x in w))
        basis.append([x / norm for x in w])
    return basis


def make_video(period, rng):
    """Return (tokens, true_count) for one synthetic repetitive video.

    Tokens = static appearance + motion on a circle in a random 2D subspace + noise.
    The motion speed drifts smoothly by about JITTER, so cycles are not identical.
    """
    u, v, appearance = orthonormal_vectors(rng, 3)
    raw = [rng.gauss(0.0, 1.0) for _ in range(T_FRAMES + SMOOTH - 1)]
    w = [sum(raw[t:t + SMOOTH]) / SMOOTH for t in range(T_FRAMES)]
    mean_w = sum(w) / T_FRAMES
    std_w = math.sqrt(sum((x - mean_w) ** 2 for x in w) / T_FRAMES)
    w = [min(2.0, max(-2.0, x / std_w)) for x in w]
    speed = [1.0 + JITTER * x for x in w]

    base = [2.0 * a for a in appearance]
    phase = rng.uniform(0.0, 2.0 * math.pi)
    gauss = rng.gauss
    tokens = []
    for s in speed:
        phase += 2.0 * math.pi * s / period
        c, sn = math.cos(phase), math.sin(phase)
        tokens.append([b + c * ui + sn * vi + NOISE * gauss(0.0, 1.0)
                       for b, ui, vi in zip(base, u, v)])
    true_count = sum(speed) / period
    return tokens, true_count


def merge_tokens(tokens, k):
    """Average every k consecutive frame tokens into one token (drops the remainder)."""
    if k == 1:
        return tokens
    n = len(tokens) // k
    return [[sum(col) / k for col in zip(*tokens[g * k:(g + 1) * k])] for g in range(n)]


class DiagonalProfile:
    """Mean cosine self-similarity at each temporal lag (diagonals of the SSM).

    Lags are computed lazily and cached, so the peak search only pays for the lags it
    actually inspects. Values are identical to computing the full profile up front.
    """

    def __init__(self, tokens):
        n = len(tokens)
        mean = [sum(col) / n for col in zip(*tokens)]
        rows = []
        for t in tokens:
            c = [a - m for a, m in zip(t, mean)]
            norm = math.sqrt(sum(x * x for x in c)) + 1e-8
            rows.append([x / norm for x in c])
        self.rows = rows
        self.length = n // 2 + 1
        self._cache = {}

    def __getitem__(self, lag):
        if lag not in self._cache:
            rows = self.rows
            n = len(rows)
            total = 0.0
            for i in range(n - lag):
                total += sum(map(mul, rows[i], rows[i + lag]))
            self._cache[lag] = total / (n - lag)
        return self._cache[lag]


def estimate_count(merged, k):
    """Count repetitions from the first strong peak of the SSM diagonal profile.

    Returns (count, detected). The peak lag is refined with a parabola so periods
    that are not a whole number of merged tokens can still be estimated. If no peak
    clears PEAK_MIN, the video is treated as non-repetitive (count 1).
    """
    prof = DiagonalProfile(merged)
    for lag in range(1, prof.length - 1):
        a, b = prof[lag - 1], prof[lag]
        if b <= PEAK_MIN or b < a:
            continue
        c = prof[lag + 1]
        if b >= c:
            denom = a - 2.0 * b + c
            delta = 0.5 * (a - c) / denom if denom < 0 else 0.0
            lag_hat = lag + min(0.5, max(-0.5, delta))
            return T_FRAMES / (lag_hat * k), True
    return 1.0, False


def run_sweep():
    """Evaluate every (period, merge factor) pair on the same set of videos."""
    rng = random.Random(SEED)
    n_p, n_k = len(PERIODS), len(MERGES)
    err = [[0.0] * n_k for _ in range(n_p)]
    within1 = [[0.0] * n_k for _ in range(n_p)]
    detected = [[0.0] * n_k for _ in range(n_p)]
    for i, period in enumerate(PERIODS):
        for _ in range(TRIALS):
            tokens, truth = make_video(period, rng)
            for j, k in enumerate(MERGES):
                count, ok = estimate_count(merge_tokens(tokens, k), k)
                err[i][j] += abs(count - truth) / truth / TRIALS
                within1[i][j] += float(abs(count - truth) <= 1.0) / TRIALS
                detected[i][j] += float(ok) / TRIALS
    return err, within1, detected


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def column_mean(matrix, j):
    return mean(row[j] for row in matrix)


# ---------------------------------------------------------------------------
# Minimal PNG figure (standard library only)
# ---------------------------------------------------------------------------

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREY = (110, 110, 110)

# 5x7 bitmap font, one int per row, bit 4 = leftmost pixel. Text is drawn upper-case.
FONT = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C),
    ",": (0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08),
    ":": (0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    "/": (0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00),
    "=": (0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00),
    "<": (0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02),
    ">": (0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
}


class Canvas:
    """A white RGB raster with just enough drawing primitives for the figure."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.px = bytearray(b"\xff" * (width * height * 3))
        self.clip = None

    def set(self, x, y, color):
        x, y = int(math.floor(x + 0.5)), int(math.floor(y + 0.5))
        if self.clip is not None:
            x0, y0, x1, y1 = self.clip
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                return
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.px[i:i + 3] = bytes(color)

    def fill(self, x0, y0, x1, y1, color):
        """Filled rectangle, x in [x0, x1), y in [y0, y1). Coordinates must be on canvas."""
        row = bytes(color) * (x1 - x0)
        for y in range(y0, y1):
            i = (y * self.w + x0) * 3
            self.px[i:i + len(row)] = row

    def box(self, x0, y0, x1, y1, color=BLACK):
        self.fill(x0, y0, x1 + 1, y0 + 1, color)
        self.fill(x0, y1, x1 + 1, y1 + 1, color)
        self.fill(x0, y0, x0 + 1, y1 + 1, color)
        self.fill(x1, y0, x1 + 1, y1 + 1, color)

    def polyline(self, pts, color, dash=None, width=1):
        """Connected line through pts; dash=(on, off) in pixels of arc length."""
        travelled = 0.0
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            seg = math.hypot(xb - xa, yb - ya)
            steps = max(1, int(seg * 2))
            for s in range(steps + 1):
                t = s / steps
                pos = travelled + seg * t
                if dash is not None and (pos % (dash[0] + dash[1])) >= dash[0]:
                    continue
                x, y = xa + (xb - xa) * t, ya + (yb - ya) * t
                self.set(x, y, color)
                if width > 1:
                    self.set(x + 1, y, color)
                    self.set(x, y + 1, color)
            travelled += seg

    def circle(self, cx, cy, r, color):
        for s in range(48):
            a = 2.0 * math.pi * s / 48
            self.set(cx + r * math.cos(a), cy + r * math.sin(a), color)

    def text(self, x, y, s, color=BLACK, scale=1, align="left", vertical=False):
        """Draw text with top at y (horizontal) or centered/anchored along y (vertical).

        Vertical text reads bottom to top; x is then the left edge of the glyphs.
        """
        s = s.upper()
        width = len(s) * 6 * scale - scale
        off = {"left": 0, "center": width // 2, "right": width}[align]
        for n, ch in enumerate(s):
            rows = FONT.get(ch, FONT[" "])
            for r, bits in enumerate(rows):
                for c in range(5):
                    if not bits & (16 >> c):
                        continue
                    for dy in range(scale):
                        for dx in range(scale):
                            along = n * 6 * scale + c * scale + dx - off
                            across = r * scale + dy
                            if vertical:
                                self.set(x + across, y - along, color)
                            else:
                                self.set(x + along, y + across, color)

    def save_png(self, path):
        stride = self.w * 3
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)  # filter type: none
            raw += self.px[y * stride:(y + 1) * stride]

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))
        pathlib.Path(path).write_bytes(png)


def grey_for(value):
    """White at 0, black at 1 (clipped), like a Greys colormap."""
    g = int(round(255 * (1.0 - min(1.0, max(0.0, value)))))
    return (g, g, g)


def make_figure(err, path):
    """Two panels: error heatmap over (P, k), and error vs k/P with analytic amplitude."""
    cv = Canvas(1240, 640)
    n_p, n_k = len(PERIODS), len(MERGES)
    cv.text(cv.w // 2, 14, "Toy on synthetic data: token merging vs self-similarity counting",
            scale=2, align="center")

    # Panel (a): heatmap of mean relative count error.
    ax, ay, cw, ch = 100, 90, 60, 44
    right, bottom = ax + n_k * cw, ay + n_p * ch
    cv.text((ax + right) // 2, 62, "(a) mean relative count error", scale=2, align="center")
    for i in range(n_p):
        top = ay + (n_p - 1 - i) * ch       # origin lower: smallest period at the bottom
        for j in range(n_k):
            val = err[i][j]
            left = ax + j * cw
            cv.fill(left, top, left + cw, top + ch, grey_for(val))
            cv.text(left + cw // 2, top + ch // 2 - 7, f"{val:.2f}",
                    WHITE if val > 0.5 else BLACK, scale=2, align="center")
        cv.text(ax - 8, top + ch // 2 - 7, str(PERIODS[i]), scale=2, align="right")
    for j, k in enumerate(MERGES):
        cv.text(ax + j * cw + cw // 2, bottom + 8, str(k), scale=2, align="center")
    cv.box(ax, ay, right, bottom)
    cv.text((ax + right) // 2, bottom + 36, "merge factor k (frames per token)",
            scale=2, align="center")
    cv.text(ax - 50, (ay + bottom) // 2, "true period P (frames)",
            scale=2, align="center", vertical=True)

    # Colorbar for panel (a).
    cx0, cx1 = right + 16, right + 32
    for y in range(ay, bottom):
        cv.fill(cx0, y, cx1, y + 1, grey_for((bottom - 1 - y) / (bottom - 1 - ay)))
    cv.box(cx0, ay, cx1, bottom)
    for v in (0.0, 0.5, 1.0):
        y = int(round(bottom - v * (bottom - ay)))
        cv.text(cx1 + 6, y - 7, f"{v:g}", scale=2)

    # Panel (b): error vs k/P, with the amplitude that survives k-frame averaging.
    bx, by, bw, bh = 760, 90, 440, 352
    bright, bbottom = bx + bw, by + bh
    x_max, y_max = 2.7, 1.2

    def to_x(r):
        return bx + r / x_max * bw

    def to_y(e):
        return bbottom - e / y_max * bh

    cv.text(bx + bw // 2, 62, "(b) error vs merge-to-period ratio", scale=2, align="center")
    cv.box(bx, by, bright, bbottom)
    for t in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        x = int(round(to_x(t)))
        cv.fill(x, bbottom, x + 1, bbottom + 5, BLACK)
        cv.text(x, bbottom + 8, f"{t:.1f}", scale=2, align="center")
    for n in range(7):
        t = 0.2 * n
        y = int(round(to_y(t)))
        cv.fill(bx - 5, y, bx, y + 1, BLACK)
        cv.text(bx - 8, y - 7, f"{t:.1f}", scale=2, align="right")
    cv.text(bx + bw // 2, bbottom + 36, "k / P (merge factor over period)",
            scale=2, align="center")
    cv.text(bx - 80, (by + bbottom) // 2, "relative count error, or amplitude",
            scale=2, align="center", vertical=True)

    cv.clip = (bx + 1, by + 1, bright - 1, bbottom - 1)
    curve = []
    for s in range(400):
        r = 0.01 + (x_max - 0.01) * s / 399
        amp = abs(math.sin(math.pi * r) / (math.pi * r))
        curve.append((to_x(r), to_y(amp)))
    cv.polyline(curve, GREY, dash=(10, 6), width=2)
    cv.polyline([(to_x(0.5), by), (to_x(0.5), bbottom)], BLACK, dash=(2, 4))
    for i, period in enumerate(PERIODS):
        for j, k in enumerate(MERGES):
            cv.circle(to_x(k / period), to_y(err[i][j]), 4, BLACK)
    cv.clip = None

    # Legend for panel (b), below the plots.
    lx, ly = 600, 515
    entries = [
        ("dash", "periodic amplitude kept by averaging (analytic)"),
        ("circle", "toy count error, one (P, k) cell"),
        ("dot", "k/P = 0.5 (two tokens per cycle)"),
    ]
    for n, (kind, label) in enumerate(entries):
        y = ly + 30 * n
        cy = y + 7
        if kind == "dash":
            cv.polyline([(lx, cy), (lx + 36, cy)], GREY, dash=(10, 6), width=2)
        elif kind == "circle":
            cv.circle(lx + 18, cy, 4, BLACK)
        else:
            cv.polyline([(lx + 18, cy - 9), (lx + 18, cy + 9)], BLACK, dash=(2, 4))
        cv.text(lx + 48, y, label, scale=2)

    cv.text(100, 610, "Synthetic data only. Not a real Video-LLM.", GREY, scale=2)
    cv.save_png(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    err, within1, detected = run_sweep()

    groups = {"lt": [], "mid": [], "gt": []}
    for i, period in enumerate(PERIODS):
        for j, k in enumerate(MERGES):
            ratio = k / period
            key = "lt" if ratio < 0.4 else ("gt" if ratio > 0.6 else "mid")
            groups[key].append(err[i][j])

    results = {"n_videos": len(PERIODS) * TRIALS}
    for k in (1, 2, 4, 8, 16):
        results[f"mae_rel_k{k}"] = round(column_mean(err, MERGES.index(k)), 4)
    for k in (1, 8):
        results[f"within1_k{k}"] = round(column_mean(within1, MERGES.index(k)), 4)
    results["err_ratio_lt_0.4"] = round(mean(groups["lt"]), 4)
    results["err_ratio_0.4_0.6"] = round(mean(groups["mid"]), 4)
    results["err_ratio_gt_0.6"] = round(mean(groups["gt"]), 4)

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    make_figure(err, OUT_DIR / "figure.png")

    print("Toy illustration on synthetic data (not a real Video-LLM).")
    print(f"Videos: {results['n_videos']}, frames each: {T_FRAMES}")
    print("Mean relative count error by merge factor k:")
    for j, k in enumerate(MERGES):
        print(f"  k={k:2d}  error={column_mean(err, j):.3f}"
              f"  within one={column_mean(within1, j):.2f}"
              f"  period found={column_mean(detected, j):.2f}")
    print("Mean relative count error by ratio k/P:")
    print(f"  k/P < 0.4: {results['err_ratio_lt_0.4']:.3f}")
    print(f"  0.4 to 0.6: {results['err_ratio_0.4_0.6']:.3f}")
    print(f"  k/P > 0.6: {results['err_ratio_gt_0.6']:.3f}")
    print("Wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
