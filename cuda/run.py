# /// script
# requires-python = ">=3.10"
# dependencies = ["cupy-cuda13x", "cuda-toolkit[cudart,nvrtc]==13.*", "numpy", "pillow"]
# ///
"""Runs slimelight.cu on an NVIDIA card and saves a picture.

    uv run cuda/run.py                     a 1920x1080 picture with a million cells
    uv run cuda/run.py --cells 8000000     more cells
    uv run cuda/run.py --bench             time the kernels instead

CuPy compiles the CUDA C++ when it starts, so you don't need nvcc.
"""
import argparse
import time
from pathlib import Path

import cupy as cp
import numpy as np
from PIL import Image

LOOKS = {  # sensor angle, turn angle, sensor distance, step, crowd, spores, decay, gain, relief, colors
    "veins": (18, 50, 34, 2.0, 4, 0.002, 0.86, 0.45, 4, "07080b 4a1f3d a3420f f2b705 fff0a6"),
    "coral": (110, 25, 18, 1.5, 2, 0.0005, 0.90, 0.50, 5, "08070c 232a6b a01c58 ff6f59 ffd9b8"),
    "lace": (45, 20, 14, 1.2, 3, 0.001, 0.92, 0.50, 4, "05090c 123c63 12708f 62d9d9 e6fff8"),
    "leaf": (22, 45, 9, 1.0, 2, 0.0004, 0.90, 0.55, 5, "060a08 134238 2a6e34 9fd348 f3ffc4"),
}
PARAMS = np.dtype(
    [(n, "i4") for n in ("width", "height", "count", "frame")]
    + [(n, "f4") for n in ("sensor_angle", "turn_angle", "sensor_dist", "step_size", "crowd", "spores", "deposit", "decay")]
)

parser = argparse.ArgumentParser(description="Slimelight in CUDA")
parser.add_argument("--look", choices=LOOKS, default="veins")
parser.add_argument("--cells", type=int, default=2**20)
parser.add_argument("--size", default="1920x1080")
parser.add_argument("--steps", type=int, default=1200)
parser.add_argument("--out", type=Path, default=Path("slimelight.png"))
parser.add_argument("--bench", action="store_true")
args = parser.parse_args()

width, height = map(int, args.size.lower().split("x"))
sensor, turn, dist, step, crowd, spores, decay, gain, relief, palette = LOOKS[args.look]
params = np.zeros((), PARAMS)
params["width"], params["height"], params["count"] = width, height, args.cells
params["sensor_angle"], params["turn_angle"] = np.radians([sensor, turn])
params["sensor_dist"], params["step_size"], params["crowd"], params["spores"] = dist, step, crowd, spores
params["decay"], params["deposit"] = decay, (1 - decay) * width * height / args.cells

kernels = cp.RawModule(code=Path(__file__).with_name("slimelight.cu").read_text(), options=("-use_fast_math",))
move_cells, update_trail, draw = (kernels.get_function(n) for n in ("move_cells", "update_trail", "draw"))

start = np.random.default_rng().random((args.cells, 4), np.float32)
cells = cp.asarray(start * np.array([width, height, 2 * np.pi, 1], np.float32))
trail, spare = (cp.zeros((height, width, 2), cp.float32) for _ in range(2))
visits = cp.zeros((height, width), cp.uint32)

cell_blocks = (-(-args.cells // 256),)
pixel_blocks = (-(-width // 16), -(-height // 16))


def run(steps):
    global trail, spare
    for _ in range(steps):
        params["frame"] += 1
        move_cells(cell_blocks, (256,), (params, cells, trail, visits))
        update_trail(pixel_blocks, (16, 16), (params, trail, spare, visits))
        trail, spare = spare, trail
    cp.cuda.Device().synchronize()


card = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
if args.bench:
    run(300)  # let a pattern form first
    started = time.perf_counter()
    run(1000)
    ms = time.perf_counter() - started
    print(f"{card}: {ms:.2f} ms per step, {1000 / ms:.0f} steps a second ({args.cells:,} cells, {width}x{height})")
else:
    run(args.steps)
    colors = cp.array([list(bytes.fromhex(c)) for c in palette.split()], cp.float32) / 255
    image = cp.zeros((height, width, 4), cp.uint8)
    draw(pixel_blocks, (16, 16), (params, trail, image, colors, cp.float32(gain), cp.float32(relief)))
    Image.fromarray(cp.asnumpy(image)[..., :3]).save(args.out)
    print(f"{card}: {args.steps} steps of {args.cells:,} cells, saved to {args.out}")
