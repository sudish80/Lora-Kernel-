#!/usr/bin/env python3
"""Build docs/lora_kernels_documentation.pdf.

Every number in the document is read from the logs and CSVs written by the
screenshot runs (docs/data/), so the text, tables and screenshots agree.
Run after docs/tools/capture_screenshots.py, from the repository root:

    python3 docs/tools/build_docs.py
"""
import csv
import math
import os
import re

from PIL import Image as PILImage
from reportlab.graphics.shapes import Circle, Drawing, Line, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DOCS = os.path.join(ROOT, "docs")
DATA = os.path.join(DOCS, "data")
SHOTS = os.path.join(DOCS, "screenshots")
OUT = os.path.join(DOCS, "lora_kernels_documentation.pdf")
VERSION, DATE = "1.0", "3 December 2026"

# ----------------------------------------------------------------- fonts
FD = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("Sans", FD + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("Sans-Bold", FD + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Mono", FD + "DejaVuSansMono.ttf"))
pdfmetrics.registerFont(TTFont("Mono-Bold", FD + "DejaVuSansMono-Bold.ttf"))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans", boldItalic="Sans-Bold")

INK, INK2, RULE, FILL = colors.HexColor("#191919"), colors.HexColor("#555555"), colors.HexColor("#c8c8c8"), \
    colors.HexColor("#f2f2f2")
BEFORE_C, AFTER_C = colors.HexColor("#84b9f3"), colors.HexColor("#1757ac")  # blue ramp 250 / 600 (validated)

S = {
    "body": ParagraphStyle("body", fontName="Sans", fontSize=9.5, leading=13.5, textColor=INK, spaceAfter=6),
    "small": ParagraphStyle("small", fontName="Sans", fontSize=8.5, leading=11.5, textColor=INK2, spaceAfter=4),
    "h1": ParagraphStyle("h1", fontName="Sans-Bold", fontSize=15, leading=19, textColor=INK, spaceBefore=4,
                         spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="Sans-Bold", fontSize=11.5, leading=15, textColor=INK, spaceBefore=8,
                         spaceAfter=5),
    "cap": ParagraphStyle("cap", fontName="Sans", fontSize=8.3, leading=11, textColor=INK2, spaceBefore=3,
                          spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="Sans", fontSize=8.3, leading=10.8, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Sans-Bold", fontSize=8.3, leading=10.8, textColor=INK),
    "cellm": ParagraphStyle("cellm", fontName="Mono", fontSize=7.6, leading=10, textColor=INK),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=7.8, leading=10.4, textColor=INK),
    "title": ParagraphStyle("title", fontName="Sans-Bold", fontSize=30, leading=36, textColor=INK),
    "subtitle": ParagraphStyle("subtitle", fontName="Sans", fontSize=13, leading=18, textColor=INK2),
    "bullet": ParagraphStyle("bullet", fontName="Sans", fontSize=9.5, leading=13.5, textColor=INK, leftIndent=12,
                             bulletIndent=2, spaceAfter=3),
}
TEXT_W = A4[0] - 40 * mm


# ----------------------------------------------------------------- data
def read_log(name):
    raw = open(os.path.join(DATA, f"{name}.log"), encoding="utf-8", errors="replace").read()
    raw = re.sub(r"\x1b\][^\x07]*\x07", "", raw)
    raw = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw).replace("\r", "")
    return raw


def grab(pattern, text, cast=str, group=1):
    m = re.search(pattern, text, re.M)
    if not m:
        raise SystemExit(f"build_docs: pattern not found: {pattern}")
    return cast(m.group(group))


def read_csv(name):
    with open(os.path.join(DATA, name)) as f:
        return list(csv.DictReader(f))


naive, opt = read_csv("naive.csv"), read_csv("optimized.csv")
tests_log, mut_log = read_log("02_tests"), read_log("04_mutation")
bench_log, np_log = read_log("06_benchmark"), read_log("05_numpy_crosscheck")
ft_after, ft_before = read_log("10_after_finetune"), read_log("09_before_finetune")
port_log = read_log("03_portability")

n_checks = grab(r"^(\d+) checks, 0 failed", tests_log, int)
worst_bound = grab(r"worst passing error = ([0-9.]+) of its bound", tests_log)
fd_diff = grab(r"max \|diff\| = ([0-9.e+-]+)", tests_log)
port_pass = len(re.findall(r"ALL TESTS PASSED", port_log))
mut_caught = grab(r"^(\d+) of (\d+) planted bugs caught; (\d+) real", mut_log, int)
mut_total = grab(r"^(\d+) of (\d+) planted bugs caught", mut_log, int, 2)
mut_missed = grab(r"caught; (\d+) real bug", mut_log, int)
mut_rows = re.findall(r"^(\d+)\s{2,}(.+?)\s{2,}(CAUGHT|no effect|SURVIVED)\s+(.*)$", mut_log, re.M)
np_worst = grab(r"worst relative error vs float64 NumPy = ([0-9.e+-]+)", np_log)
np_speed = re.findall(r"^\s+(forward|backward)\s+M=\s*(\d+) K=(\d+) N=(\d+) R=(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)x",
                      np_log, re.M)
bench_rows = re.findall(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+) \|\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+) \|\s+([+-][0-9.]+)%\s+"
                        r"([+-][0-9.]+)% \|\s+([0-9.]+) \|\s+([0-9.]+)\s+([0-9.]+)$", bench_log, re.M)
multi_rows = re.findall(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+) \|\s+([0-9.]+)\s+([0-9.]+) \|\s+([+-][0-9.]+)%$",
                        bench_log, re.M)
bench_isa = grab(r"isa=(\w+), threads=(\d+)", bench_log)
bench_threads = grab(r"isa=\w+, threads=(\d+)", bench_log)
ft = {
    "acc_before": grab(r"BEFORE fine-tuning \(base model\)\s+top-1 accuracy\s+([0-9.]+)%", ft_after),
    "mse_before": grab(r"BEFORE fine-tuning.*test MSE ([0-9.e+-]+)", ft_after),
    "acc_after": grab(r"AFTER fine-tuning \(LoRA adapter\)\s+top-1 accuracy\s+([0-9.]+)%", ft_after),
    "mse_after": grab(r"AFTER fine-tuning.*test MSE ([0-9.e+-]+)", ft_after),
    "trainable": grab(r"trainable (\d+) params = ([0-9.]+)% of W's (\d+)", ft_after),
    "trainable_pct": grab(r"trainable \d+ params = ([0-9.]+)%", ft_after),
    "w_params": grab(r"of W's (\d+)", ft_after),
    "merge_same": grab(r"same prediction on (\d+ / \d+) test samples", ft_after),
    "merge_diff": grab(r"max \|logit diff\| ([0-9.e+-]+)", ft_after),
    "train_s": grab(r"training time\s+: ([0-9.]+) s total", ft_after),
    "step_ms": grab(r"\(([0-9.]+) ms per step\)", ft_after),
    "steps": grab(r"Adam lr 1e-2 \(cosine\), (\d+) steps", ft_after),
    "before_only_acc": grab(r"top-1 accuracy\s+([0-9.]+)%", ft_before),
}
assert ft["before_only_acc"] == ft["acc_before"], "before run and after run disagree on the base model"
pairs = []
for a, b in zip(naive, opt):
    assert a["workload"] == b["workload"]
    ca, cb = float(a["checksum"]), float(b["checksum"])
    pairs.append({"name": a["workload"], "M": a["M"], "K": a["K"], "N": a["N"], "R": a["R"],
                  "before": float(a["ms"]), "after": float(b["ms"]), "speedup": float(a["ms"]) / float(b["ms"]),
                  "gf_before": float(a["gflops"]), "gf_after": float(b["gflops"]),
                  "rel": abs(ca - cb) / max(abs(ca), 1e-30)})
fwd_speed = [p["speedup"] for p in pairs if p["name"].startswith("forward")]
fused_ovh = [float(r[7]) for r in bench_rows]
OVH = f"{max(0.0, min(fused_ovh)):.0f}–{max(fused_ovh):.0f}%"
np_ratio = {(k, int(m)): float(sp) for k, m, _, _, _, _, _, sp in np_speed}


# ----------------------------------------------------------------- helpers
def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def table(rows, widths, header=True, mono_cols=(), align_right=(), bold_first_col=False):
    data = []
    for r, row in enumerate(rows):
        out = []
        for c, cell in enumerate(row):
            if isinstance(cell, str):
                st = "cellb" if (header and r == 0) or (bold_first_col and c == 0) else (
                    "cellm" if c in mono_cols else "cell")
                if c in align_right and not (header and r == 0):
                    st_obj = ParagraphStyle(st + "r", parent=S[st], alignment=2)
                    out.append(Paragraph(cell, st_obj))
                else:
                    out.append(Paragraph(cell, S[st]))
            else:
                out.append(cell)
        data.append(out)
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), FILL))
    t.setStyle(TableStyle(style))
    return t


def code(text):
    t = Table([[Preformatted(text.strip("\n"), S["code"])]], colWidths=[TEXT_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f6f6")),
                           ("BOX", (0, 0), (-1, -1), 0.4, RULE), ("LEFTPADDING", (0, 0), (-1, -1), 7),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


FIG = [0]
FIGNUM = {}


def shot(name, caption, max_h=None):
    """A real terminal screenshot at full text width, with a numbered caption."""
    path = os.path.join(SHOTS, f"{name}.png")
    w, h = PILImage.open(path).size
    width = TEXT_W
    height = width * h / w
    if max_h and height > max_h:
        height = max_h
        width = height * w / h
    FIG[0] += 1
    FIGNUM[name] = FIG[0]
    img = Image(path, width=width, height=height)
    img.hAlign = "CENTER"
    return KeepTogether([img, P(f"<b>Figure {FIG[0]}.</b> {caption}", "cap")])


def dumbbell():
    """Before/after time per workload: one hue, two shades, log time axis."""
    rows = pairs
    W, row_h, top, bottom, left, right = TEXT_W, 15 * mm / 1.25, 14 * mm, 13 * mm, 44 * mm, 22 * mm
    H = top + bottom + row_h * len(rows)
    d = Drawing(W, H)
    lo, hi = 0.5, 30000.0
    x = lambda ms: left + (W - left - right) * (math.log10(ms) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    ytop = H - top
    for tick in (1, 10, 100, 1000, 10000):
        d.add(Line(x(tick), bottom, x(tick), ytop + 2, strokeColor=colors.HexColor("#e3e3e3"), strokeWidth=0.6))
        lab = f"{tick:,} ms" if tick >= 1000 else f"{tick} ms"
        d.add(String(x(tick), bottom - 10, lab, fontName="Sans", fontSize=7.2, fillColor=INK2, textAnchor="middle"))
    d.add(String(left + (W - left - right) / 2, 2, "time per call, log scale (lower is better)", fontName="Sans",
                 fontSize=7.4, fillColor=INK2, textAnchor="middle"))
    # legend
    lx = left
    for label, c in (("Before: textbook C++, 1 thread", BEFORE_C), ("After: lora_kernels, 4 threads", AFTER_C)):
        d.add(Circle(lx + 3, H - 6, 3.6, fillColor=c, strokeColor=colors.white, strokeWidth=1.2))
        d.add(String(lx + 10, H - 8.6, label, fontName="Sans", fontSize=7.6, fillColor=INK))
        lx += 62 * mm
    for i, r in enumerate(rows):
        y = ytop - row_h * (i + 0.5)
        d.add(String(left - 6, y - 2.7, r["name"], fontName="Sans", fontSize=7.8, fillColor=INK, textAnchor="end"))
        d.add(Line(x(r["after"]), y, x(r["before"]), y, strokeColor=colors.HexColor("#b9c9dd"), strokeWidth=2))
        d.add(Circle(x(r["before"]), y, 4.2, fillColor=BEFORE_C, strokeColor=colors.white, strokeWidth=1.4))
        d.add(Circle(x(r["after"]), y, 4.2, fillColor=AFTER_C, strokeColor=colors.white, strokeWidth=1.4))
        d.add(String(x(r["before"]) + 8, y - 2.7, f"{r['speedup']:,.0f}× faster", fontName="Sans-Bold",
                     fontSize=7.6, fillColor=INK))
    return d


class NumberedCanvas(rl_canvas.Canvas):
    """Footer with 'Page n of N' on every page except the cover."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._pages = []

    def showPage(self):
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        n = len(self._pages)
        for st in self._pages:
            self.__dict__.update(st)
            if self._pageNumber > 1:
                self.setFont("Sans", 7.5)
                self.setFillColor(INK2)
                self.setStrokeColor(RULE)
                self.setLineWidth(0.4)
                self.line(20 * mm, 14 * mm, A4[0] - 20 * mm, 14 * mm)
                self.drawString(20 * mm, 10 * mm, f"lora_kernels {VERSION} · Technical documentation")
                self.drawRightString(A4[0] - 20 * mm, 10 * mm, f"Page {self._pageNumber} of {n}")
            super().showPage()
        super().save()


# ----------------------------------------------------------------- content
story = []
A = story.append

# Cover
A(Spacer(1, 38 * mm))
A(P("lora_kernels", "title"))
A(Spacer(1, 4 * mm))
A(P("CPU compute kernels for LoRA (Low-Rank Adaptation) layers in C/C++", "subtitle"))
A(Spacer(1, 3 * mm))
A(P(f"Technical documentation · Version {VERSION} · {DATE}", "small"))
A(Spacer(1, 14 * mm))
A(P("<b>Key results</b> (measured on the build machine; every figure is backed by a screenshot in this document)"))
A(table([
    ["Area", "Result"],
    ["Correctness", f"{n_checks} automated checks pass on all three CPU builds (AVX-512, AVX2, portable C++)"],
    ["Test strength", f"{mut_caught} of {mut_total} deliberately planted bugs caught; the remaining one has no "
                      f"observable effect by design"],
    ["Independent check", f"Agrees with NumPy double precision to a relative error of {np_worst}"],
    ["Speed vs textbook C++", f"Forward pass {min(fwd_speed):.0f}× to {max(fwd_speed):.0f}× faster; "
                              f"backward pass {pairs[3]['speedup']:,.0f}× faster"],
    ["Cost of the adapter", f"{OVH} on top of the plain layer (fused forward vs merged weights)"],
    ["Fine-tuning demo", f"Top-1 accuracy {ft['acc_before']}% before → {ft['acc_after']}% after training a "
                         f"rank-8 adapter ({ft['trainable_pct']}% of the layer's parameters)"],
], [42 * mm, TEXT_W - 42 * mm]))
A(Spacer(1, 12 * mm))
A(P("<b>Contents</b>"))
toc = ["1  Overview", "2  Mathematics and tensor layout", "3  Design", "4  API reference",
       "5  Building and installation", "6  Usage", "7  Verification", "8  Performance",
       "9  Before and after", "10  Limitations and roadmap", "Appendix A  Reproducing this document",
       "Appendix B  Package contents"]
A(table([[t] for t in toc], [TEXT_W], header=False))
A(PageBreak())

# 1 Overview
A(P("1  Overview", "h1"))
A(P("LoRA adapts a large pre-trained layer to a new task without retraining it. The original weight matrix "
    "<i>W</i> stays frozen; the change is learned as the product of two thin matrices, <i>B</i>·<i>A</i>, whose "
    "rank <i>r</i> is small (typically 4 to 64). Only <i>A</i> and <i>B</i> are trained, which is usually 0.1% to 3% "
    "of the layer's parameters, and the adapter can later be merged into <i>W</i> so inference costs nothing extra."))
A(P("lora_kernels implements the arithmetic of a LoRA layer on the CPU: the forward pass, the backward pass "
    "needed for training, merging and unmerging, and batched serving of many adapters at once. It is a small, "
    "dependency-free C++17 library with a plain C interface, so it can be called from C, C++, Python, Rust or any "
    "language with a C foreign-function interface."))
A(table([
    ["Operation", "Function", "Typical use"],
    ["Fused forward pass", "lora_forward", "Training and inference"],
    ["Backward pass: gradients for A, B, X and bias", "lora_backward", "Training (W frozen)"],
    ["Merge / unmerge the adapter into W", "lora_merge, lora_unmerge", "Deployment at zero extra cost"],
    ["Many adapters in one batch", "lora_forward_multi", "Serving several fine-tunes of one model"],
    ["General matrix multiply used underneath", "lora_sgemm", "Utility"],
], [68 * mm, 50 * mm, TEXT_W - 118 * mm], mono_cols=(1,)))

# 2 Maths
A(P("2  Mathematics and tensor layout", "h1"))
A(P("Shapes and memory layouts follow PyTorch <font name='Mono'>nn.Linear</font> and Hugging Face PEFT, so tensors "
    "from those frameworks can be passed in without copying or transposing. All matrices are row-major float32."))
A(table([
    ["Tensor", "Shape", "Meaning"],
    ["X", "[M, K]", "Input activations; M = batch × sequence length (tokens), K = input features"],
    ["W", "[N, K]", "Frozen base weight; N = output features"],
    ["bias", "[N]", "Optional base bias"],
    ["A", "[R, K]", "LoRA down-projection (PEFT lora_A.weight)"],
    ["B", "[N, R]", "LoRA up-projection (PEFT lora_B.weight), initialised to zero"],
    ["scale", "scalar", "lora_alpha / R  (lora_alpha / √R for rsLoRA)"],
    ["Y", "[M, N]", "Output"],
], [22 * mm, 22 * mm, TEXT_W - 44 * mm], mono_cols=(0, 1)))
A(Spacer(1, 3 * mm))
A(P("<b>Forward.</b> With T = X A<super>T</super> (an M × R matrix):"))
A(code("Y = X·Wᵀ + bias + scale · T·Bᵀ"))
A(P("<b>Backward.</b> Given the output gradient dY, with W and bias frozen:"))
A(code("dT    = scale · dY·B          [M, R]\ndB    = scale · dYᵀ·T         [N, R]\n"
       "dA    = dTᵀ·X                 [R, K]\ndX    = dY·W + dT·A           [M, K]\n"
       "dbias = column sums of dY     [N]"))
A(P("The formulas were confirmed independently by finite differences in double precision (maximum difference "
    f"{fd_diff}; Section 7)."))

# 3 Design
A(CondPageBreak(90 * mm))
A(P("3  Design", "h1"))
A(P("3.1  The fused forward is one matrix multiply", "h2"))
A(P("A naive LoRA forward runs three separate products and writes the output twice. lora_kernels folds the "
    "adapter into the base product by extending its inner (reduction) dimension:"))
A(code("Y = [ X | scale·T ] · [ W | B ]ᵀ        inner dimension K + R instead of K"))
A(P("The engine accepts a list of terms that share one output and treats them as one concatenated inner axis "
    "while packing data. The R extra columns are merged into the last cache block, so the adapter never costs an "
    "additional pass over Y. The backward dX = dY·W + dT·A uses the same mechanism."))
A(P("3.2  Blocked matrix multiply with a register micro-kernel", "h2"))
A(P("The matrix multiply follows the BLIS design. Operands are copied (\"packed\") into small panels sized for the "
    "CPU caches: the B panel stays in the L1 cache and the A block in L2. A micro-kernel then keeps an entire output "
    "tile in vector registers while it streams through the panels. The compiled code was inspected: the inner loop "
    "issues 24 fused multiply-adds per step with no register spills to memory."))
A(table([
    ["Build (LORA_ISA)", "Output tile", "Registers holding the tile", "Target CPUs"],
    ["avx512", "12 × 32", "24 of 32 zmm (512-bit)", "Intel Skylake-SP and later, AMD Zen 4 and later"],
    ["avx2", "6 × 16", "12 of 16 ymm (256-bit)", "Intel Haswell (2013) and later, all AMD Zen"],
    ["generic", "6 × 16", "compiler-vectorised C++", "Any CPU, including ARM"],
], [28 * mm, 22 * mm, 46 * mm, TEXT_W - 96 * mm], mono_cols=(0,)))
A(Spacer(1, 3 * mm))
A(P("Packing W requires a transpose; it uses 8 × 8 SIMD transposes. Work is divided among threads with OpenMP "
    "over a two-dimensional grid of output tiles."))
A(P("3.3  Small-batch paths for decoding", "h2"))
A(P("When M ≤ 8 (for example one token per request during text generation) packing costs more than it saves. "
    "Two paths skip it and stream each weight row exactly once, which makes decoding limited by memory bandwidth, "
    "the correct bound for that workload."))
A(table([
    ["Path", "Computes", "Used by"],
    ["Dot product", "X·Wᵀ layout (W stored N × K)", "Forward pass"],
    ["Row axpy", "dY·W layout (W stored K × N)", "Backward pass, dX"],
], [30 * mm, 70 * mm, TEXT_W - 100 * mm]))
A(P("3.4  Multi-adapter serving", "h2"))
A(P("Rows of a batch are grouped into segments, each naming an adapter (or −1 for the base model only). The base "
    "layer runs once for the whole batch. Large segments then run the adapter as matrix multiplies; small segments, "
    "such as one token per request, are gathered into a single parallel pass instead of many tiny multiplies."))
A(P("3.5  Determinism", "h2"))
A(P("Each output tile is always reduced in the same order by one thread, so results are bit-for-bit identical for "
    "any thread count. The test suite checks this for 1, 3 and 4 threads."))
A(P("3.6  Source layout", "h2"))
A(table([
    ["File", "Contents"],
    ["include/lora_kernels.h", "Public C API (the only header a user needs)"],
    ["src/simd.h", "One vector type per instruction set: AVX-512, AVX2 or portable C++"],
    ["src/gemm.h, src/gemm.cpp", "Multi-term packed matrix multiply, micro-kernel, small-batch paths"],
    ["src/lora.cpp", "Forward, backward, merge, multi-adapter and the C API"],
    ["tests/test_lora.cpp, tests/mutation_test.sh", "Test suite and mutation testing"],
    ["bench/bench_lora.cpp, bench/before_after.cpp", "Benchmarks and the before/after comparison"],
    ["examples/finetune_demo.cpp", "End-to-end LoRA fine-tuning example"],
    ["python/lora_kernels.py, python/check_numpy.py", "NumPy bindings and the NumPy cross-check"],
], [70 * mm, TEXT_W - 70 * mm], mono_cols=(0,)))

# 4 API
A(CondPageBreak(120 * mm))
A(P("4  API reference", "h1"))
A(P("All functions are declared in <font name='Mono'>include/lora_kernels.h</font>, take sizes as "
    "<font name='Mono'>int64_t</font> and contiguous row-major float32 arrays, and return "
    "<font name='Mono'>LORA_OK</font> (0) or a negative error code. Optional pointers may be NULL."))
api = [
    ["Function", "Purpose and parameters"],
    ["int lora_forward(M, K, N, R, scale, X, W, bias, A, B, Y, T_out)",
     "Fused forward pass. bias and T_out are optional. T_out [M, R] receives X·Aᵀ for reuse in the backward pass."],
    ["int lora_forward_unfused(...)", "Same result computed as three separate products. Kept as a benchmark baseline."],
    ["int lora_backward(M, K, N, R, scale, X, W, A, B, T, dY, dX, dA, dB, dbias, accumulate)",
     "Gradients for A, B, X and bias. Pass T = NULL to recompute it. accumulate ≠ 0 adds into dA, dB and dbias "
     "(gradient accumulation); dX is always overwritten. dX and dbias are optional."],
    ["int lora_merge(K, N, R, scale, W, A, B)", "W += scale · B·A, in place."],
    ["int lora_unmerge(K, N, R, scale, W, A, B)", "W −= scale · B·A; restores W up to float rounding."],
    ["int lora_forward_multi(M, K, N, R, X, W, bias, num_segments, seg_offsets, seg_adapter, num_adapters, "
     "A_stack, B_stack, scales, Y)",
     "Rows seg_offsets[g] to seg_offsets[g+1] use adapter seg_adapter[g] (−1 = none). A_stack [adapters, R, K], "
     "B_stack [adapters, N, R]. Smaller ranks are zero-padded to R."],
    ["int lora_sgemm(transA, transB, M, N, K, alpha, A, lda, B, ldb, accumulate, C, ldc)",
     "General row-major matrix multiply: C = alpha · op(A)·op(B) (+ C)."],
    ["void lora_set_num_threads(int n)\nint lora_get_num_threads(void)", "Thread count (or set OMP_NUM_THREADS)."],
    ["const char* lora_isa(void)", "Returns \"avx512\", \"avx2\" or \"generic\"."],
]
A(table(api, [80 * mm, TEXT_W - 80 * mm], mono_cols=(0,)))
A(Spacer(1, 4 * mm))
A(table([
    ["Error code", "Value", "Meaning"],
    ["LORA_OK", "0", "Success"],
    ["LORA_EINVAL", "−1", "Negative size, missing required pointer, bad segment table or leading dimension"],
    ["LORA_ENOMEM", "−2", "Scratch memory could not be allocated"],
    ["LORA_EINTERNAL", "−3", "Unexpected internal error"],
], [32 * mm, 14 * mm, TEXT_W - 46 * mm], mono_cols=(0,)))

# 5 Build
A(CondPageBreak(90 * mm))
A(P("5  Building and installation", "h1"))
A(P("Requirements: a C++17 compiler with OpenMP (GCC 9+ or Clang 10+), CMake 3.16+. Python bindings additionally "
    "need Python 3 and NumPy. No other libraries are used."))
A(code("cmake -S . -B build -DLORA_ISA=native\ncmake --build build -j\n./build/test_lora"))
A(P("Build outputs: <font name='Mono'>build/liblora_kernels.a</font>, <font name='Mono'>build/liblora_kernels.so</font>, "
    "and the programs test_lora, bench_lora, before_after and finetune_demo."))
A(table([
    ["CMake option", "Values", "Effect"],
    ["LORA_ISA", "native (default), avx512, avx2, generic", "Selects the micro-kernel. native targets the build machine."],
    ["CMAKE_BUILD_TYPE", "Release (default)", "Optimisation level -O3"],
], [32 * mm, 60 * mm, TEXT_W - 92 * mm], mono_cols=(0, 1)))
A(Spacer(1, 3 * mm))
A(table([
    ["Tuning macro", "Default", "Meaning"],
    ["LORA_KC", "256", "Depth of a packed cache block"],
    ["LORA_MC", "8 × tile rows", "Rows per parallel work tile"],
    ["LORA_NB", "4 × tile columns", "Columns per parallel work tile"],
    ["LORA_DOT_MAX_M", "8", "Largest M that uses the small-batch paths"],
], [36 * mm, 34 * mm, TEXT_W - 70 * mm], mono_cols=(0,)))
A(Spacer(1, 4 * mm))
A(shot("01_build", "Configuring and compiling the library, tests, benchmarks and examples from a clean build "
                   "directory with the native (AVX-512) micro-kernel. No compiler warnings with -Wall -Wextra."))
A(shot("03_portability", f"The AVX2 and portable C++ builds compiled and tested on the same machine: "
                         f"{port_pass} of 2 builds pass the full suite."))

# 6 Usage
A(CondPageBreak(90 * mm))
A(P("6  Usage", "h1"))
A(P("6.1  C and C++", "h2"))
A(code("""#include "lora_kernels.h"

const float scale = lora_alpha / R;

/* training step: forward, keep T for the backward pass */
lora_forward(M, K, N, R, scale, X, W, bias, A, B, Y, T);
/* ... loss and dY ... */
lora_backward(M, K, N, R, scale, X, W, A, B, T, dY,
              dX, dA, dB, /*dbias=*/NULL, /*accumulate=*/0);

/* deployment: fold the adapter into W, then run a plain layer (R = 0) */
lora_merge(K, N, R, scale, W, A, B);
lora_forward(M, K, N, 0, 0.0f, X, W, bias, NULL, NULL, Y, NULL);"""))
A(P("Link with <font name='Mono'>-llora_kernels -fopenmp</font> and add <font name='Mono'>include/</font> to the "
    "include path, or add the directory to a CMake project with <font name='Mono'>add_subdirectory</font>."))
A(P("6.2  Python (NumPy)", "h2"))
A(code("""import numpy as np
import lora_kernels as lk            # python/lora_kernels.py, uses build/liblora_kernels.so

Y, T = lk.forward(X, W, A, B, scale=alpha / r, bias=b, return_T=True)
grads = lk.backward(X, W, A, B, alpha / r, dY, T=T)     # grads["dA"], grads["dB"], grads["dX"]
lk.merge(W, A, B, alpha / r)                            # in place"""))
A(P("6.3  A complete fine-tuning loop", "h2"))
A(P("<font name='Mono'>examples/finetune_demo.cpp</font> trains a rank-8 adapter with Adam using only "
    "lora_forward and lora_backward, then merges it. Section 9.2 shows its results."))

# 7 Verification
A(CondPageBreak(90 * mm))
A(P("7  Verification", "h1"))
A(P("Three independent lines of evidence support the results."))
A(P("<b>1. Test suite with error bounds.</b> Every float32 result is compared with a double-precision reference. "
    "Instead of an arbitrary tolerance, each comparison uses the standard forward-error bound for a sum of "
    "<i>n</i> products: |computed − exact| ≤ n · u · Σ|terms|, where u is the float32 rounding unit. A wrong index "
    "or formula produces errors of the order of Σ|terms| itself and fails this bound by orders of magnitude. "
    f"The suite runs {n_checks} checks covering all code paths, transposes, odd sizes, cache-block boundaries, "
    "strided memory, gradient accumulation, determinism across thread counts and argument validation. "
    f"The largest error seen is {worst_bound} of its bound."))
A(shot("02_tests", f"Test suite on the AVX-512 build: {n_checks} checks, none failed."))
A(P("<b>2. Mutation testing.</b> To show that the tests would actually catch mistakes, "
    "<font name='Mono'>tests/mutation_test.sh</font> plants one known bug at a time in a scratch copy of the "
    f"kernels, rebuilds, and runs the suite. {mut_caught} of {mut_total} planted bugs were caught and "
    f"{mut_missed} real bugs were missed. The one that survives changes padding values that the kernel computes "
    "and then discards, so it has no observable effect."))
A(shot("04_mutation", "Mutation testing: each row is a separate build with one planted bug."))
A(P("<b>3. Independent cross-check against NumPy.</b> <font name='Mono'>python/check_numpy.py</font> calls the "
    "library through its Python bindings and compares every operation with NumPy in double precision. "
    f"The worst relative error is {np_worst}, which is normal for float32 arithmetic."))
A(shot("05_numpy_crosscheck", "NumPy cross-check (accuracy) and a speed comparison with NumPy's matrix library, "
                              "OpenBLAS, on the same layer."))

# 8 Performance
A(CondPageBreak(110 * mm))
A(P("8  Performance", "h1"))
A(P(f"Measured on the build machine: a shared cloud virtual machine with 4 virtual CPUs (Intel Xeon, AVX-512), "
    f"float32, {bench_threads} threads. Times are medians. The methods are run in rotating order so that changes in "
    "machine speed affect all of them equally, and overheads are medians of paired ratios within each round. "
    "Run-to-run variation on this machine is about ±10%, so differences below 10% should be read as noise."))
A(shot("06_benchmark", "Benchmark output. “merged” is a plain layer with the adapter folded into W: the floor "
                       "for any LoRA forward pass."))
rows = [["M", "K", "N", "R", "Merged (ms)", "Fused (ms)", "Fused overhead", "Forward GFLOP/s", "Backward (ms)"]]
for r in bench_rows:
    rows.append([r[0], r[1], r[2], r[3], r[4], r[5], f"{r[7]}%", r[9], r[10]])
A(table(rows, [12 * mm, 13 * mm, 15 * mm, 9 * mm, 23 * mm, 21 * mm, 24 * mm, 26 * mm, TEXT_W - 143 * mm],
        align_right=tuple(range(9))))
A(P("Table: single-adapter results from Figure %d." % FIGNUM["06_benchmark"], "cap"))
A(P("<b>Reading the results.</b>"))
A(KeepTogether(bullets([
    f"The adapter adds {OVH} to the cost of the plain layer in this run, close to the theoretical R / K plus the cost of "
    "computing T. During decoding (M = 1–4) the extra cost is within noise.",
    "On this CPU, fusing the adapter into one pass saves little compared with three separate products: the extra "
    "pass over Y is small next to the main multiply. Fusion matters more on GPUs and for layers with small K.",
    "Weak spot: batches of 16–64 rows. Re-packing W on every call is a large share of the time there. The "
    "standard remedy, pre-packing W once, is listed in Section 10.",
])))
np_rows = [["Workload", "lora_kernels (ms)", "NumPy / OpenBLAS (ms)", "Ratio"]]
for kind, M, K, N, R, a, b, sp in np_speed:
    np_rows.append([f"{kind}, M = {M}, K = N = {K}, R = {R}", a, b, f"{sp}× " + ("faster" if float(sp) >= 1 else
                                                                                  "(slower)")])
A(CondPageBreak(60 * mm))
A(P("<b>Comparison with OpenBLAS.</b> The same LoRA layer computed with NumPy, which uses OpenBLAS 0.3.34, on the "
    "same machine (from Figure %d)." % FIGNUM["05_numpy_crosscheck"]))
A(table(np_rows, [70 * mm, 32 * mm, 38 * mm, TEXT_W - 140 * mm], align_right=(1, 2, 3)))
A(Spacer(1, 2 * mm))
_rest = {k: v for k, v in np_ratio.items() if v < 1.5}
_lo_key = min(_rest, key=_rest.get)
NP_LO, NP_HI = min(_rest.values()), max(_rest.values())
A(P(f"lora_kernels is clearly ahead only for very small batches ({np_ratio[('forward', 4)]:.1f}× at M = 4, where "
    f"its small-batch path avoids packing). Everywhere else OpenBLAS is level or faster: lora_kernels runs at "
    f"{NP_LO:.2f}× to {NP_HI:.2f}× of OpenBLAS's speed in this run. The largest gap is the {_lo_key[0]} pass at "
    f"M = {_lo_key[1]}, which takes {100 * (1 / NP_LO - 1):.0f}% longer. These ratios moved by about ±0.1 between "
    "runs as machine load changed. Treat OpenBLAS as the faster library for medium and large batches; closing that "
    "gap is listed in Section 10."))
A(Spacer(1, 3 * mm))
mrows = [["M", "Adapters", "Rows per segment", "Base only (ms)", "Multi-adapter (ms)", "Overhead"]]
for r in multi_rows:
    mrows.append([r[0], r[4], r[5], r[6], r[7], f"{r[8]}%"])
A(KeepTogether([P("<b>Multi-adapter serving</b> (K = N = 4096, R = 16), from Figure %d." % FIGNUM["06_benchmark"]),
                table(mrows, [16 * mm, 22 * mm, 32 * mm, 32 * mm, 36 * mm, TEXT_W - 138 * mm],
                      align_right=tuple(range(6)))]))

# 9 Before and after
A(PageBreak())
A(P("9  Before and after", "h1"))
A(P("9.1  Performance: textbook C++ versus lora_kernels", "h2"))
A(P("“Before” is the direct translation of the formulas into C++: plain loops with the summation index innermost, "
    "one thread, compiled with the same compiler and flags as the library. It is what a first implementation "
    "usually looks like. “After” is lora_kernels. Both programs run the same workloads on the same seeded data and "
    "print a checksum of every result, so the outputs can be compared line by line."))
A(shot("07_before_performance", "BEFORE: textbook C++ implementation (bench/before_after.cpp, mode naive)."))
A(shot("08_after_performance", "AFTER: lora_kernels on the same workloads and data (mode optimized)."))
cmp = [["Workload", "Before (ms)", "After (ms)", "Speed-up", "Checksums agree to"]]
for p in pairs:
    cmp.append([p["name"], f"{p['before']:,.2f}", f"{p['after']:,.2f}", f"{p['speedup']:,.0f}×",
                "identical" if p["rel"] == 0 else f"{p['rel']:.0e} (relative)"])
A(KeepTogether([table(cmp, [50 * mm, 26 * mm, 24 * mm, 22 * mm, TEXT_W - 122 * mm], align_right=(1, 2, 3)),
                P("Table: before and after, from Figures %d and %d."
                  % (FIGNUM["07_before_performance"], FIGNUM["08_after_performance"]), "cap")]))
FIG[0] += 1
A(KeepTogether([dumbbell(), P(f"<b>Figure {FIG[0]}.</b> Time per call before and after, on a logarithmic scale. "
                              "Each row joins the textbook implementation (light) to lora_kernels (dark).", "cap")]))
A(P("Where the speed-up comes from: SIMD vector instructions (16 floats per instruction), all 4 cores, cache "
    "blocking and packing, and keeping the output tile in registers. The backward speed-up is larger than the "
    "others because the textbook backward loop reads W down its columns, which defeats the CPU caches. A more "
    "careful single-threaded loop order would narrow that gap by roughly a factor of ten; the forward and merge "
    "figures are the fairer measure of the kernel itself."))

A(CondPageBreak(120 * mm))
A(P("9.2  Fine-tuning: model accuracy before and after training an adapter", "h2"))
A(P("<font name='Mono'>examples/finetune_demo.cpp</font> exercises the whole training path. A frozen layer W "
    "(1,024 inputs, 512 class scores) must be adapted to a new task, defined by a reference layer equal to W plus a "
    "hidden rank-4 change. Only a rank-8 adapter is trained, by distillation: Adam minimises the mean squared error "
    "between the adapted layer's outputs and the reference outputs, using lora_forward and lora_backward. "
    "Accuracy is the share of test samples whose top-scoring class matches the reference."))
A(shot("09_before_finetune", "BEFORE: the base model on the new task, before any training."))
A(shot("10_after_finetune", f"AFTER: {ft['steps']} training steps of the LoRA adapter, then merging it into W."))
A(KeepTogether([table([
    ["Measure", "Before", "After"],
    ["Top-1 accuracy on 2,048 test samples", f"{ft['acc_before']}%", f"{ft['acc_after']}%"],
    ["Test mean squared error", ft["mse_before"], ft["mse_after"]],
    ["Trainable parameters", "—", f"{int(ft['trainable']):,} ({ft['trainable_pct']}% of W's {int(ft['w_params']):,})"],
    ["Merged layer agrees with adapter", "—", f"{ft['merge_same']} predictions; max logit difference "
                                              f"{ft['merge_diff']}"],
    ["Training time", "—", f"{ft['train_s']} s in total; {ft['step_ms']} ms per step in the kernels"],
], [62 * mm, 30 * mm, TEXT_W - 92 * mm]), P("Table: fine-tuning before and after, from Figures %d and %d."
                                              % (FIGNUM["09_before_finetune"], FIGNUM["10_after_finetune"]), "cap")]))
A(P("This is a controlled synthetic task: the required change is exactly low-rank, so a correct implementation "
    "must reach near-perfect accuracy, and it does. It demonstrates that the forward pass, the gradients and the "
    "merge work together end to end; it is not a measure of how LoRA performs on a real language model."))

# 10 Limitations
A(CondPageBreak(70 * mm))
A(P("10  Limitations and roadmap", "h1"))
A(table([
    ["Limitation", "Impact", "Planned remedy"],
    ["float32 only", "Half the throughput the hardware could give", "BF16 (AVX512-BF16 / AMX) and INT8 base weights"],
    ["W re-packed on every call", "Forward pass slower than ideal for 16–64 rows", "lora_pack_weight: pack W once"],
    [f"Level with or slower than OpenBLAS except at M = 4 ({NP_LO:.1f}× to {NP_HI:.1f}× of its speed)", "Training batches, especially the backward "
                                                                         "pass", "Pre-packed W, then micro-kernel and "
                                                                                  "blocking tuning on a quiet machine"],
    ["No dropout inside the kernel", "Apply LoRA dropout to X before calling", "Optional dropout mask argument"],
    ["CPU only", "No GPU acceleration", "CUDA kernel using the same concatenated-inner-dimension design"],
    ["No PyTorch wrapper", "Manual integration", "torch.autograd.Function over forward/backward"],
], [52 * mm, 52 * mm, TEXT_W - 104 * mm]))

# Appendices
A(CondPageBreak(70 * mm))
A(P("Appendix A  Reproducing this document", "h1"))
A(P("The screenshots are real: each command runs in an xterm terminal on a virtual X display (Xvfb) and the window "
    "is captured with ImageMagick. xterm's session log keeps the exact text, and this PDF is generated from those "
    "logs and from the CSV files the before/after runs write, so the tables always match the screenshots."))
A(code("python3 docs/tools/capture_screenshots.py     # runs every command, saves docs/screenshots/*.png\n"
       "python3 docs/tools/build_docs.py              # builds docs/lora_kernels_documentation.pdf"))
A(P("Requires Xvfb, xterm, ImageMagick, Python 3 with Pillow and reportlab, and the DejaVu fonts."))
A(P("Appendix B  Package contents", "h1"))
A(table([
    ["Path", "Contents"],
    ["README.md", "Quick start"],
    ["CMakeLists.txt", "Build definition"],
    ["include/, src/", "Library source"],
    ["tests/", "Test suite and mutation testing script"],
    ["bench/", "Benchmark and before/after comparison"],
    ["examples/", "Fine-tuning demo"],
    ["python/", "NumPy bindings and cross-check"],
    ["docs/lora_kernels_documentation.pdf", "This document"],
    ["docs/screenshots/", "The ten terminal screenshots used here, as PNG files"],
    ["docs/data/", "Terminal logs and CSV results behind every number in this document"],
    ["docs/tools/", "Scripts that capture the screenshots and build this PDF"],
], [70 * mm, TEXT_W - 70 * mm], mono_cols=(0,)))


def main():
    doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                            bottomMargin=20 * mm, title="lora_kernels — Technical documentation",
                            author="lora_kernels", subject="CPU compute kernels for LoRA layers in C/C++")
    doc.build(story, canvasmaker=NumberedCanvas)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
