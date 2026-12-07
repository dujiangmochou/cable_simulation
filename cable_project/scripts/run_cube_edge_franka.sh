#!/usr/bin/env bash
set -euo pipefail

# Run from any directory; append ordinary demo options to override these defaults.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec uv run --no-sync --with PyOpenGL -m cable_sim.examples cable_cube_edge \
    --viewer gl --clamps franka --render-fps 30 \
    --levels 0.002 0.005 0.01 0.02 0.04 \
    --output ../runs/cube_edge/live.json "$@"
