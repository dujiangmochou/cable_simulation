# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent trial accounting. Audit records never enter online control."""


def summarize_trials(trials):
    """Count unique starts and audit-confirmed outcomes, retaining unknowns.

    Each trial is one record, including failed starts. Retries belong in its
    events. Mixed feedback/comparison modes must be summarized separately.
    """
    rows = list(trials)
    ids = [r["trial_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("DUPLICATE_TRIAL_ID")
    groups = {(r["feedback_mode"], r["comparison_mode"]) for r in rows}
    if len(groups) > 1:
        raise ValueError("MIXED_COMPARISON_GROUPS")
    for row in rows:
        if row["audit_seated"] not in (True, False, "unknown"):
            raise ValueError("INVALID_AUDIT_LABEL")
        if row["audit_seated"] is True and not row["pull_ready"]:
            raise ValueError("AUDITED_SEAT_WITHOUT_PULL_READY")
    n = len(rows)
    ready = sum(bool(r["pull_ready"]) for r in rows)
    seated = sum(r["audit_seated"] is True for r in rows)
    unknown = sum(r["audit_seated"] == "unknown" for r in rows)
    unknown_ready = sum(r["audit_seated"] == "unknown" and bool(r["pull_ready"]) for r in rows)
    return {
        "N_started": n, "N_pull_ready": ready, "N_seated_after_verify": seated,
        "N_declared_seated": sum(bool(r["declared_seated"]) for r in rows),
        "N_unknown_audit": unknown,
        "N_false_declarations": sum(bool(r["declared_seated"]) and r["audit_seated"] is False for r in rows),
        "audit_coverage": (n - unknown) / n if n else None,
        "success_rate": seated / n if n and not unknown else None,
        "success_rate_bounds": [seated / n, (seated + unknown) / n] if n else None,
        "conditional_success_rate": seated / ready if ready and not unknown_ready else None,
        "conditional_success_rate_bounds": [seated / ready, (seated + unknown_ready) / ready] if ready else None,
        "status": "fully_audited" if not unknown else "not_fully_confirmed",
        "ab_conclusion": "尚无 A/B 结论",
    }
