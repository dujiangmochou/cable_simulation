#!/usr/bin/env bash
set -euo pipefail

# Run from any directory and include the ImGui backend's OpenGL dependency.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec uv run --with PyOpenGL -m cable_sim.examples dual_franka_cable_cut --viewer gl "$@"
