"""Generate initial Xiaolong Y1 / PEG workcells for simulation."""

import argparse
import json
from pathlib import Path

import numpy as np
from cable_endpoint_clearance import endpoint_clearance
from cable_sim.data_cable import CableAssetConfig
from cable_sim.examples.cable._routing_initialization import sample_random_placement
from cable_sim.routing import RoutingBench, RoutingLayout

HERE = Path(__file__).resolve().parent


def tile_bounds(bench, tile):
    if not 1 <= tile <= bench.columns * bench.rows:
        raise ValueError(f"Tile {tile} is outside the workcell")
    top_row, col = divmod(tile - 1, bench.columns)
    row = bench.rows - 1 - top_row
    lo = bench.module_origin([row, col])[:2]
    return [row, col], lo, lo + [bench.column_widths[col], bench.row_heights[row]]


def centerline_distance(point, line):
    start = line[:-1]
    delta = np.diff(line, axis=0)
    fraction = np.sum((point - start) * delta, axis=1) / np.maximum(np.sum(delta**2, axis=1), 1e-20)
    return np.linalg.norm(start + fraction.clip(0, 1)[:, None] * delta - point, axis=1).min()


def sample_cable(rng, cable, initial, cfg):
    angles = np.deg2rad(np.arange(360))[:, None]
    cos, sin = np.cos(angles), np.sin(angles)
    for _ in range(10000):
        seed = int(rng.integers(0, 2**63, dtype=np.int64))
        try:
            points, _ = sample_random_placement(cable, initial, seed=seed, board_top_m=0.0)
        except ValueError:
            continue
        tangent = points[-1] - points[-2]
        plug = points[-1] + 0.021 * tangent / np.linalg.norm(tangent)
        clearance = endpoint_clearance(
            points, reference_xy=plug[:2], radius_m=cfg["plug_clearance_m"], cable_radius_m=cable.data["cable"]["radius_m"]
        )
        if not clearance["passed"]:
            continue
        anchor = rng.uniform(cfg["anchor_min_xy_m"], cfg["anchor_max_xy_m"])
        dx, dy = (points[:, :2] - points[0, :2]).T
        x = cos * dx - sin * dy + anchor[0]
        y = sin * dx + cos * dy + anchor[1]
        xmin, ymin = cfg["cable_min_xy_m"]
        xmax, ymax = cfg["cable_max_xy_m"]
        valid = np.flatnonzero(((x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)).all(axis=1))
        if valid.size:
            rotation = int(rng.choice(valid))
            initial.update(sampling_seed=seed, fixed_start_xy_m=anchor.tolist(), rotation_about_start_deg=rotation)
            return np.column_stack((x[rotation], y[rotation]))
    raise ValueError("No cable placement fits the configured bounds")


def generate(seed, cfg, scene, clip_tile):
    rng = np.random.default_rng(seed)
    bench = RoutingBench(RoutingLayout(scene["layout"]))
    sample = scene["cable_material_sample"]
    cable = CableAssetConfig(sample["config"], directory=HERE.parents[1] / sample["resource_directory"])
    line = sample_cable(rng, cable, scene["initialization"], cfg)
    fixtures = {item["id"]: item for item in scene["layout"]["fixtures"]}
    if clip_tile is None:
        clip_tile = int(rng.choice(cfg["clip_tiles"]))
    if clip_tile not in cfg["clip_tiles"]:
        raise ValueError(f"Clip tile {clip_tile} is outside clip_tiles")
    _, lo, hi = tile_bounds(bench, clip_tile)
    inset = np.asarray(cfg["clip_inset_xy_m"])
    for _ in range(1000):
        clip = rng.uniform(lo + inset, hi - inset)
        if centerline_distance(clip, line) >= cfg["clip_cable_clearance_m"]:
            break
    else:
        raise ValueError("No clip position satisfies cable clearance")
    yaw = float(rng.uniform(*cfg["clip_yaw_deg"]))
    for key in ("Y1", "Y1_SUPPORT"):
        item = fixtures[key]
        item.update(local_xy_m=(clip - bench.module_origin(item["module"])[:2]).tolist(), yaw_deg=yaw)

    module, lo, hi = tile_bounds(bench, cfg["peg_tile"])
    half = np.array(cfg["peg_footprint_half_xy_m"])
    edge = cfg["peg_board_edge_clearance_m"]
    peg_lo = np.maximum(lo, bench.offset - bench.size / 2 + edge) + half
    peg_hi = np.minimum(hi, bench.offset + bench.size / 2 - edge) - half
    for _ in range(1000):
        peg = rng.uniform(peg_lo, peg_hi)
        # The bounding circle conservatively covers the rectangular peg footprint.
        if centerline_distance(peg, line) > np.linalg.norm(half) + cable.data["cable"]["radius_m"]:
            break
    else:
        raise ValueError("No peg placement clears the initial cable")
    fixtures["PEG"].update(module=module, local_xy_m=(peg - lo).tolist())

    for _ in range(1000):
        tile = int(rng.choice(cfg["target_tiles"]))
        _, lo, hi = tile_bounds(bench, tile)
        target = rng.uniform(lo + cfg["target_inset_m"], hi - cfg["target_inset_m"])
        if min(np.linalg.norm(target - clip), np.linalg.norm(target - peg)) >= cfg["target_fixture_clearance_m"]:
            break
    else:
        raise ValueError("No target point satisfies fixture clearance")
    scene["seed"] = seed
    scene["scene_provenance"] = {"generator": "workspace_y_peg", "seed": seed, "tile": clip_tile, "yaw_deg": yaw}
    return {
        "source": f"workspace_y_peg_{seed}",
        "direction": -1,
        "goal_tile": tile,
        "target_xy": target.tolist(),
        "peg_pose": bench.fixture_pose(fixtures["PEG"]).tolist(),
        "helper_parked": True,
        "sampling_trial": 14,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for scene.json and task.json")
    parser.add_argument("--clip-tile", type=int, help="Fix the Xiaolong tile, otherwise sample it")
    parser.add_argument("--sampling", type=Path, default=HERE / "sampling.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    scene = json.loads((HERE / "scene_template.json").read_text())
    task = generate(args.seed, json.loads(args.sampling.read_text()), scene, args.clip_tile)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in (("scene", scene), ("task", task)):
        (args.output / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(f"{args.output}  Y1 tile {scene['scene_provenance']['tile']} -> PEG -> target tile {task['goal_tile']}")


if __name__ == "__main__":
    main()
