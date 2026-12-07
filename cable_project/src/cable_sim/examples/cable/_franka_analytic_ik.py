# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Optional FR3 geometric candidates; collision and path checks stay in the servo."""

import importlib

import numpy as np
from scipy.spatial.transform import Rotation


def _matrix(pose):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


class _GeometricCandidates:
    """Adapt frankik 1.0.0's distinct FK hand and IK flange conventions.

    Its compiled joint ranges differ from our URDF. Candidate generation tries
    both library limit sets, then applies the actual model limits. Numerical IK
    remains necessary when the library does not cover a valid FR3 branch.
    """

    def __init__(self, arm):
        frankik = importlib.import_module("frankik")
        self.backend = frankik
        self.base = _matrix(arm.base_pose)
        self.raw_to_tcp = np.linalg.inv(frankik.fk(arm.q[:7])) @ np.linalg.inv(self.base) @ _matrix(arm.tcp())
        self.hand = np.eye(4)
        self.hand[:3, :3] = Rotation.from_euler("z", -np.pi / 4).as_matrix()
        self.hand[2, 3] = 0.1034
        self.lower = arm.model.joint_limit_lower.numpy()[:7]
        self.upper = arm.model.joint_limit_upper.numpy()[:7]
        original = arm.q.copy()
        try:
            for fraction in (0.25, 0.5, 0.75):
                q = original.copy()
                q[:7] = self.lower + fraction * (self.upper - self.lower)
                arm.fk(q)
                predicted = self.base @ frankik.fk(q[:7]) @ self.raw_to_tcp
                actual = _matrix(arm.tcp())
                distance = np.linalg.norm(predicted[:3, 3] - actual[:3, 3])
                angle = Rotation.from_matrix(predicted[:3, :3].T @ actual[:3, :3]).magnitude()
                if distance > 2e-6 or angle > 2e-5:
                    raise ValueError("GEOMETRIC_IK_MODEL_MISMATCH")
        finally:
            arm.fk(original)

    def solve(self, pose, seed, *, opening, gripper):
        desired = np.linalg.inv(self.base) @ _matrix(pose) @ np.linalg.inv(self.raw_to_tcp) @ np.linalg.inv(self.hand)
        samples = np.unique(np.r_[seed[6], np.linspace(self.lower[6] + 0.1, self.upper[6] - 0.1, 61)])
        candidates = []
        for q7 in samples:
            for fr3 in (True, False):
                for q in self.backend.ik_full(desired, seed[:7].astype(float), float(q7), is_fr3=fr3):
                    if not np.isfinite(q).all() or np.any(q < self.lower) or np.any(q > self.upper):
                        continue
                    if any(np.max(np.abs(q - previous[:7])) < 1e-5 for previous in candidates):
                        continue
                    candidates.append(np.r_[q, [opening, opening]] if gripper else q.copy())
        return sorted(candidates, key=lambda q: np.linalg.norm(q[:7] - seed[:7]))
