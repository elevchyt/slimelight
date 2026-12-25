# Slimelight

**A million slime mold cells, simulated live on your graphics card.**

### [Open the live demo → slimelight-gpu.vercel.app](https://slimelight-gpu.vercel.app)

[![Slimelight running in the browser](docs/screenshot.jpg)](https://slimelight-gpu.vercel.app)

Every cell follows three rules: smell the trail ahead, turn towards the strongest smell, and leave a trail of its own. Nobody draws the veins. They appear because a million cells do this 60 times a second.

Drag to feed the cells, switch patterns, or press **CPU** to see the same simulation without a graphics card.

## Where the GPU comes in

The simulation is written three times for the GPU, and once for the CPU to compare against:

| Version | Runs on | Code |
|---|---|---|
| CUDA C++ | NVIDIA cards | [`cuda/slimelight.cu`](cuda/slimelight.cu) |
| WebGPU compute shaders | Browsers with WebGPU | [`src/shaders/agents.wgsl`](src/shaders/agents.wgsl), [`trail.wgsl`](src/shaders/trail.wgsl) |
| WebGL2 | Other browsers | [`src/shaders/webgl.ts`](src/shaders/webgl.ts) |
| Plain TypeScript | One CPU core | [`src/sim/cpu.ts`](src/sim/cpu.ts) |

Browsers can't run CUDA, so the website uses WebGPU, or WebGL2 where WebGPU is missing. The CUDA version runs on your own machine.

Each step has two parts. One GPU thread per cell reads the trail at three points, turns, moves and marks its new pixel with an atomic add. Then one thread per pixel blurs the trail, fades it and adds the new marks.

### Timing

Time for one step of 1,048,576 cells at 1920 × 1080:

| | Time per step | Steps per second |
|---|---|---|
| Ryzen 5 7600, one core (TypeScript in Node) | 203 ms | 5 |
| GeForce GTX 1650 (CUDA) | 5.9 ms | 169 |

That is about 34 times faster on an entry-level card from 2019. The CPU version uses one core and no SIMD, so a tuned multi-core version would close part of the gap. Run both yourself:

```bash
uv run cuda/run.py --bench
node scripts/bench-cpu.ts
```

## Run the CUDA version

You need an NVIDIA card (GTX 16 series or newer), its driver, and [uv](https://docs.astral.sh/uv/). You don't need the CUDA toolkit: CuPy compiles the kernels when the script starts.

```bash
uv run cuda/run.py --look coral
uv run cuda/run.py --cells 8000000 --size 3840x2160
```

It saves a picture. The looks are `veins`, `coral`, `lace` and `leaf`:

![Four patterns rendered with CUDA](docs/cuda-looks.jpg)

## Run the website

```bash
pnpm install
pnpm dev
```

Add `?gpu=webgl` to the address to skip WebGPU and compare the two.

## Credits

The rules come from Jeff Jones, *Characteristics of pattern formation and evolution in approximations of Physarum transport networks* (Artificial Life, 2010). The crowding limit, the spores and the wet-surface lighting are additions.
