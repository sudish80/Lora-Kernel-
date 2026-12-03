#!/usr/bin/env python3
"""Capture real terminal screenshots of the project's commands.

Each command runs in an actual xterm on a virtual X display (Xvfb); the
window is grabbed with ImageMagick `import`. xterm's own session log
(-l -lf) keeps the exact text the window showed, in docs/data/<name>.log,
so the documentation's tables use the same numbers as the screenshots.

Run from the repository root:  python3 docs/tools/capture_screenshots.py [name ...]
Needs: Xvfb, xterm, ImageMagick (import), Pillow, DejaVu Sans Mono.
"""
import os
import shlex
import subprocess
import sys
import tempfile
import time

from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SHOTS = os.path.join(ROOT, "docs", "screenshots")
DATA = os.path.join(ROOT, "docs", "data")
DISPLAY = ":77"
BG = (30, 30, 30)  # xterm background #1e1e1e
COLS, ROWS = 104, 64

# name -> list of shell commands, run in order in one terminal session
SHOTS_SPEC = [
    ("01_build", ["rm -rf build", "cmake -S . -B build -DLORA_ISA=native", "cmake --build build -j4"]),
    ("02_tests", ["./build/test_lora"]),
    ("03_portability", ["for isa in avx2 generic; do cmake -S . -B build-$isa -DLORA_ISA=$isa > /dev/null && "
                        "cmake --build build-$isa -j4 > /dev/null && ./build-$isa/test_lora | sed -n '1p;$p'; done"]),
    ("04_mutation", ["tests/mutation_test.sh"]),
    ("05_numpy_crosscheck", ["python3 python/check_numpy.py"]),
    ("06_benchmark", ["./build/bench_lora"]),
    ("07_before_performance", ["./build/before_after naive --csv docs/data/naive.csv"]),
    ("08_after_performance", ["./build/before_after optimized --csv docs/data/optimized.csv"]),
    ("09_before_finetune", ["./build/finetune_demo --steps 0"]),
    ("10_after_finetune", ["./build/finetune_demo"]),
]

PROMPT = r"\033[1;32mroot@vm\033[0m:\033[1;34m/home/user/lora_kernels\033[0m# "


def wait_for(path, timeout):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > timeout:
            raise TimeoutError(path)
        time.sleep(0.2)


def crop(png):
    """Cut the xterm window out of the root window and drop unused rows."""
    im = Image.open(png).convert("RGB")
    # window = bounding box of everything that is not the black root background
    win = im.crop(im.convert("L").point(lambda v: 255 if v > 0 else 0).getbbox())
    wp = win.load()
    last = 0
    for y in range(win.size[1]):
        if any(wp[x, y] != BG for x in range(0, win.size[0], 2)):
            last = y
    win = win.crop((0, 0, win.size[0], min(win.size[1], last + 18)))
    win.save(png, optimize=True)
    return win.size


def capture(name, cmds):
    os.makedirs(SHOTS, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    done = os.path.join(tempfile.gettempdir(), f"shot_{name}.done")
    if os.path.exists(done):
        os.remove(done)
    log = os.path.join(DATA, f"{name}.log")
    if os.path.exists(log):
        os.remove(log)
    script = "cd " + shlex.quote(ROOT) + "\n"
    for c in cmds:
        script += f"printf '{PROMPT}%s\\n' {shlex.quote(c)}\n{c}\n"
    script += f"printf '{PROMPT}'\ntouch {shlex.quote(done)}\nexec sleep 600\n"
    term = subprocess.Popen(
        ["xterm", "-display", DISPLAY, "-geometry", f"{COLS}x{ROWS}+0+0", "-fa", "DejaVu Sans Mono", "-fs", "15",
         "-bg", "#1e1e1e", "-fg", "#d4d4d4", "-cr", "#d4d4d4", "-b", "16", "+sb",
         "-xrm", "XTerm*color2: #6a9955", "-xrm", "XTerm*color10: #73c991",
         "-xrm", "XTerm*color4: #569cd6", "-xrm", "XTerm*color12: #569cd6",
         "-xrm", "XTerm*cursorBlink: false", "-l", "-lf", log, "-title", name,
         "-e", "bash", "-c", script],
        env={**os.environ, "DISPLAY": DISPLAY, "LANG": "C.UTF-8"})
    try:
        wait_for(done, 900)
        time.sleep(1.0)  # let xterm paint the last line
        png = os.path.join(SHOTS, f"{name}.png")
        subprocess.run(["import", "-display", DISPLAY, "-window", "root", png], check=True)
        size = crop(png)
        print(f"{name:24s} {size[0]}x{size[1]}  ->  docs/screenshots/{name}.png")
    finally:
        term.kill()
        term.wait()


def main():
    wanted = set(sys.argv[1:])
    xvfb = subprocess.Popen(["Xvfb", DISPLAY, "-screen", "0", "2000x1800x24", "-br", "-nolisten", "tcp"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.5)
        for name, cmds in SHOTS_SPEC:
            if not wanted or name in wanted:
                capture(name, cmds)
    finally:
        xvfb.kill()
        xvfb.wait()


if __name__ == "__main__":
    main()
