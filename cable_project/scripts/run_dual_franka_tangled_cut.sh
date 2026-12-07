#!/usr/bin/env bash
set -euo pipefail

# Product-backed cable bundle, photo-layout Frankas and an interactive GL viewer.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec uv run --no-sync python -m cable_sim.examples dual_franka_tangled_cut --viewer gl "$@"
