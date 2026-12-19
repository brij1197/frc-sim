# frc-hybrid

3D hybrid particle-in-cell code: kinetic ions, massless electron fluid, fields solved from the particles each step (Ohm's law + Faraday). Simulates two FRC plasmoids translating, merging by reconnection, and being compressed.

## Build and run

```bash
cmake -B build && cmake --build build
./build/hybrid > run.txt
python3 scripts/check_golden.py --exact golden/baseline_diag.txt run.txt
```

The run writes a frame every 20 steps to `out/`. To turn them into images (needs numpy and matplotlib):

```bash
python3 scripts/render.py   # out/frame_*.bin -> frames/f_*.png
```

## Golden baseline

`golden/baseline_diag.txt` is the diagnostics output of the prototype. Every change must match it: exactly for pure refactors, within `--tol 0.01` once threads or the GPU change the order of floating-point sums.
