# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Audit recorded task control intervals and authoritative cut events."""

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from run_cable_skill import _write


def audit(run):
    report = json.loads((run / "task_report.json").read_text())
    rows = [json.loads(line) for line in (run / "actions.jsonl").read_text().splitlines()]
    transitions = [json.loads(line) for line in (run / "task_transitions.jsonl").read_text().splitlines()]
    events = json.loads((run / "events.json").read_text())
    rules = json.loads((run / "episode.json").read_text())["task"]
    checks = {
        "initialized": report["initialization_completed"],
        "no_runtime_error": report["error"] is None and report["state"] != "ERROR",
        "ground_truth": report["observation_source"] == "ground_truth",
        "dynamic_execution": report["execution_mode"] == "dynamic_joint_drives_prescribed_pneumatic_cutter",
        "one_interval_per_row": bool(rows),
        "continuous_clock": bool(rows),
        "complete_finite_commands": bool(rows),
        "one_terminal_per_instance": True,
        "root_handoff_after_terminal_interval": True,
        "single_start_per_instance": True,
        "core_never_schedules_cut": True,
        "no_cut_request_during_cancel": True,
        "cut_events_not_repeated_or_refunded": True,
        "exposed_never_places": True,
        "place_follows_live_free_pull": True,
        "all_original_targets_retained": rules["target_ids"] == report["permissions"]["target_ids"],
        "success_requires_full_retention": True,
        "source_snapshot_hashes": True,
    }
    terminals, starts, requests = {}, {}, []
    previous = None
    previous_root = None
    completed = set()
    last_pull_outcome = None
    if (run / "controller_restore.json").exists():
        restored = json.loads((run / "controller_restore.json").read_text())
        if (
            restored.get("active_skill") == "PullCable"
            and restored.get("terminal_result_status") == "DONE"
            and restored.get("terminal_time_s") is not None
            and restored["terminal_time_s"] < restored["time_s"]
        ):
            last_pull_outcome = restored.get("terminal_result_outcome")
    for row in rows:
        post = row.get("post_execution", {})
        checks["one_interval_per_row"] &= bool(
            row.get("command_applied")
            and post.get("step_count") == row["step_count"] + 1
            and abs(post.get("time_s", -1) - row["sim_time_s"] - 1 / 60) < 1e-7
        )
        if previous is not None:
            checks["continuous_clock"] &= bool(
                row["step_count"] == previous["step_count"] + 1
                and abs(row["sim_time_s"] - previous["post_execution"]["time_s"]) < 1e-7
            )
        command = row["command"]
        checks["complete_finite_commands"] &= bool(
            len(command["joint_targets"]) == 2
            and len(command["finger_bias_N"]) == 2
            and all(np.isfinite(q).all() for q in command["joint_targets"])
            and np.isfinite(command["finger_bias_N"]).all()
            and np.isfinite(command["blade_angle_rad"])
        )
        instance = row["skill_instance_id"]
        if previous_root and previous_root != instance:
            checks["root_handoff_after_terminal_interval"] &= previous_root in completed
        if instance is not None and instance != previous_root:
            checks["root_handoff_after_terminal_interval"] &= instance not in completed
            if row["skill_id"] == "PlaceCable":
                checks["place_follows_live_free_pull"] &= last_pull_outcome == "FREE"
        if instance is not None and row["status"] in ("DONE", "FAILED", "CANCELLED"):
            terminals[instance] = terminals.get(instance, 0) + 1
            completed.add(instance)
            if row["skill_id"] == "PullCable":
                last_pull_outcome = row["outcome"] if row["status"] == "DONE" else None
        if rules["cut_budget"] == 0:
            checks["core_never_schedules_cut"] &= row["skill_id"] != "CutCable"
        request = command.get("cut_request")
        if request:
            checks["no_cut_request_during_cancel"] &= not row.get("cancellation_request")
            requests.append((request["handle"]["cable_id"], round(request["material_s_m"], 8)))
        previous, previous_root = row, instance
    checks["one_terminal_per_instance"] = all(count == 1 for count in terminals.values())
    for transition in transitions:
        root = transition.get("root")
        if transition["reason"].startswith("START_") and root:
            instance = root["instance_id"]
            starts[instance] = starts.get(instance, 0) + 1
        result = transition.get("result") or {}
        if (
            transition["old_state"] == "PULL"
            and result.get("status") == "DONE"
            and result.get("outcome") == "EXPOSED"
            and not transition["reason"].startswith("START_")
        ):
            checks["exposed_never_places"] &= transition["new_state"] not in ("PLACE", "CUT", "SUCCESS")
    checks["single_start_per_instance"] = all(count == 1 for count in starts.values())
    event_keys = [(event["cable_id"], round(event["material_s_m"], 8)) for event in events]
    checks["cut_events_not_repeated_or_refunded"] = bool(
        len(set(event_keys)) == len(event_keys)
        and len(set(requests)) == len(requests)
        and all(key in event_keys for key in requests)
        and report["authoritative_cut_count"] == len(events) <= rules["cut_budget"]
        and all(b["observation"]["cut_count"] >= a["observation"]["cut_count"] for a, b in pairwise(rows))
    )
    if report["state"] == "SUCCESS":
        monitor = report["task_monitor"]
        checks["success_requires_full_retention"] = bool(
            monitor["success"]
            and monitor["hold_seconds"] >= rules["hold_seconds"]
            and monitor["released_without_robot_support"]
            and monitor["all_material_contained"]
            and {d["cable_id"] for d in monitor["destinations"]} == set(rules["target_ids"])
            and monitor["removed_fraction"] >= rules["required_removed_fraction"] - 1e-9
        )
    for relative, digest in report["implementation"].items():
        checks["source_snapshot_hashes"] &= (
            hashlib.sha256((run / "source" / relative).read_bytes()).hexdigest() == digest
        )
    return {
        "run": str(run.resolve()),
        "state": report["state"],
        "reason": report["reason"],
        "checks": checks,
        "passed": all(checks.values()),
        "intervals": len(rows),
        "simulated_s": rows[-1].get("post_execution", {}).get("time_s", rows[-1]["sim_time_s"]) - rows[0]["sim_time_s"]
        if rows
        else 0,
        "cut_events": len(events),
        "terminal_instances": len(terminals),
        "post_commit_cancelled_cut": any(
            item["skill"] == "CutCable" and item["status"] == "CANCELLED" and item["metrics"].get("committed")
            for item in report.get("results", [])
        ),
        "scope": report["sources"]["scope"],
        "report_sha256": hashlib.sha256((run / "task_report.json").read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run)
    _write(args.run / "physical_checks.json", result)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
