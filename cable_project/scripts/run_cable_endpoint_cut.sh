#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec uv run --no-sync python -m cable_sim.examples dual_franka_endpoint_cut --viewer gl "$@"
