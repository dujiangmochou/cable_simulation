# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Show a plug and receptacle with materials, frontal and oblique closeups.

Geometry inspection only: parts are separated and face the camera. Run the
connector_socket example to interact with the physical mating assembly.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.viewer
from cable_sim._data_cable_geometry import connector_meshes, normals, rotate
from cable_sim.connectors import ConnectorLibrary, SocketAsset
from cable_sim.examples.cable._data_cable_render import VideoWriter


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connector", default="hdmi", choices=ConnectorLibrary.load().socket_names)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--seconds", type=float, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spec = ConnectorLibrary.load().connector(args.connector)
    socket = SocketAsset(args.connector)
    span = max(spec["dimensions_m"]["housing"][:2])
    separation = max(0.044, span * 2)
    height = 0.12
    half = np.sqrt(0.5)
    placements = (
        (connector_meshes(spec), [-separation / 2, -abs(spec["mating"]["tip_z_m"]), height], [half, 0, 0, half]),
        (socket.parts, [separation / 2, 0, height], [0, half, half, 0]),
    )
    builder = newton.ModelBuilder()
    model = builder.finalize()
    viewer = newton.viewer.ViewerGL(headless=True, width=1920, height=1080)
    viewer.set_model(model)
    viewer.show_collision = False
    viewer.renderer.exposure = 2.0
    viewer.renderer.ambient_ground = (0.5, 0.5, 0.55)
    viewer.camera.fov, viewer.camera.near = 30, 0.0005
    groups = {}
    for index, (parts, position, quaternion) in enumerate(placements):
        for _name, points, triangles, material in parts:
            groups.setdefault((index, json.dumps(material, sort_keys=True)), []).append(
                (
                    position + rotate(np.array(quaternion), points),
                    triangles,
                    rotate(np.array(quaternion), normals(points, triangles)),
                )
            )
    meshes = []
    for (index, key), pieces in groups.items():
        points, triangles, normal, offset = [], [], [], 0
        for p, t, n in pieces:
            points.append(p)
            triangles.append(t + offset)
            normal.append(n)
            offset += len(p)
        meshes.append(
            (
                f"part_{index}/{len(meshes)}",
                wp.array(np.concatenate(points), dtype=wp.vec3),
                wp.array(np.concatenate(triangles).reshape(-1), dtype=int),
                wp.array(np.concatenate(normal), dtype=wp.vec3),
                json.loads(key),
            )
        )
    writer = VideoWriter(args.output / f"{args.connector}_inspection.mp4", 60, executable=args.ffmpeg)
    count = max(2, round(args.seconds * 60))
    try:
        for frame in range(count):
            # Hold the front view, then reveal insertion depth and the metal shell.
            hold = min(1.5, args.seconds * 0.25)
            fraction = np.clip((frame / 60 - hold) / max(args.seconds - hold, 1 / 60), 0, 1)
            angle = float(fraction * np.pi / 5)
            distance = max(0.12, separation * 2.9)
            eye = (distance * np.sin(angle), distance * np.cos(angle), height + distance * 0.30 * fraction)
            viewer.set_camera(pos=wp.vec3(eye))
            viewer.camera.look_at((0, 0, height))
            viewer.begin_frame(frame / 60)
            for name, p, t, n, mat in meshes:
                viewer.log_mesh(
                    name,
                    p,
                    t,
                    normals=n,
                    color=tuple(mat["color"]),
                    roughness=mat["roughness"],
                    metallic=mat.get("metallic", 0),
                    opacity=mat.get("opacity", 1),
                )
            viewer.end_frame()
            image = viewer.get_frame().numpy()
            writer.write(image)
            if frame in (0, count - 1):
                view = "front" if frame == 0 else "oblique"
                Image.fromarray(image).save(args.output / f"{args.connector}_{view}.png")
    finally:
        writer.close()
    try:
        # Render each face directly at full resolution instead of enlarging a
        # small crop. Screen horizontal axes reverse when looking along -Y.
        for name, index, x in (("plug", 0, -separation / 2), ("socket", 1, separation / 2)):
            selected = [p.numpy() for mesh_name, p, *_ in meshes if mesh_name.startswith(f"part_{index}/")]
            cloud = np.concatenate(selected)
            center = (cloud.min(0) + cloud.max(0)) / 2
            distance = max(np.ptp(cloud, axis=0).max() * 2.4, 0.055)
            for view in ("front", "oblique"):
                target = np.array([x, 0, height]) if view == "front" else center
                direction = np.array([0.0, 1.0, 0.0]) if view == "front" else np.array([0.75, 1, 0.65])
                direction /= np.linalg.norm(direction)
                viewer.set_camera(pos=wp.vec3(target + direction * (0.064 if view == "front" else distance)))
                viewer.camera.fov = 26
                viewer.camera.look_at(target)
                viewer.begin_frame(args.seconds)
                for mesh_name, p, t, n, mat in meshes:
                    viewer.log_mesh(
                        mesh_name,
                        p,
                        t,
                        normals=n,
                        color=tuple(mat["color"]),
                        roughness=mat["roughness"],
                        metallic=mat.get("metallic", 0),
                        opacity=mat.get("opacity", 1),
                        hidden=not mesh_name.startswith(f"part_{index}/"),
                    )
                viewer.end_frame()
                Image.fromarray(viewer.get_frame().numpy()).save(args.output / f"{args.connector}_{name}_{view}.png")
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
