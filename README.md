# 2D MAC Grid CFD

Validation-first Python/NumPy implementation of a 2D incompressible MAC grid fluid simulator.

## Scope

Included in v1:

- Row-major `[j, i]` MAC grid arrays.
- Closed-wall normal velocity boundaries.
- Bilinear sampling for cell and face fields.
- Divergence, Jacobi pressure solve, and pressure projection.
- Semi-Lagrangian dye and velocity advection.
- Deterministic mouse force and dye injection APIs.
- Headless dye renderer.

Excluded from v1: viscosity, vorticity confinement, obstacles, free surfaces, FLIP/PIC, buoyancy, turbulence, adaptive meshes, advanced UI, and real-time performance targets.

## Commands

```bash
python -m pytest
python -m macfluid.render --steps 10 --out smoke.png
```

The renderer writes a PNG file without requiring a display server.
