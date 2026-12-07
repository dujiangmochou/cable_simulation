# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test the GL mesh material state without creating an OpenGL context."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import warp as wp

from newton._src.viewer.gl.opengl import MeshGL, RenderVertex
from newton._src.viewer.viewer_gl import ViewerGL


class _Mesh:
    def __init__(self, points, indices, device, **kwargs):
        self.dynamic = kwargs["dynamic"]
        self.num_points = self.max_points = points
        self.num_indices = self.max_indices = indices
        self.material = (0.5, 0, 0, 0)
        self.texture_id = None

    def update(self, points, indices, normals, uvs, texture, **kwargs):
        self.texture_id = 1 if texture is not None else None


class TestMeshTexture(unittest.TestCase):
    @unittest.skipUnless(wp.is_cuda_available(), "Require CUDA to check CPU-authored meshes in a CUDA viewer.")
    def test_cpu_authored_mesh_with_cuda_viewer(self):
        """Pack CPU vertices locally and refresh normals when topology changes."""
        mesh = MeshGL.__new__(MeshGL)
        mesh.device = wp.get_device("cuda:0")
        mesh.num_points = mesh.max_points = 3
        mesh.num_indices = mesh.max_indices = 3
        mesh.vertices = wp.zeros(3, dtype=RenderVertex, device=mesh.device)
        mesh._host_vertices = None
        mesh.vertex_cuda_buffer = mesh.index_cuda_buffer = None
        mesh.indices = mesh.normals = None
        mesh.texture_id = mesh._texture_image = None
        mesh.dynamic = True
        mesh.vbo, mesh.ebo = 1, 2
        points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3, device="cpu")
        indices = wp.array([0, 1, 2], dtype=wp.int32, device="cpu")
        uv = wp.array([[0, 0], [1, 0], [0, 1]], dtype=wp.vec2, device="cpu")
        with patch("newton._src.viewer.gl.opengl.RendererGL.gl", MagicMock()):
            mesh.update(points, indices, None, uv)
            self.assertEqual(mesh._host_vertices.device, wp.get_device("cpu"))
            vertices = mesh._host_vertices.numpy()
            np.testing.assert_array_equal(vertices["pos"], points.numpy())
            np.testing.assert_array_equal(vertices["uv"], uv.numpy())
            np.testing.assert_allclose(vertices["normal"], [[0, 0, 1]] * 3)
            indices.assign([0, 2, 1])
            mesh.update(points, indices, None, uv)
            np.testing.assert_allclose(mesh._host_vertices.numpy()["normal"], [[0, 0, -1]] * 3)

    def test_reuse_texture_and_detect_in_place_edits(self):
        """Retain unchanged textures while uploading edited pixels and removal."""
        mesh = MeshGL.__new__(MeshGL)
        mesh.texture_id = None
        mesh._texture_image = None
        texture = np.full((4, 4, 3), 128, dtype=np.uint8)
        gl = MagicMock()
        with (
            patch("newton._src.viewer.gl.opengl.RendererGL.gl", gl),
            patch("newton._src.viewer.gl.opengl._upload_texture_from_file", side_effect=[11, 12]) as upload,
        ):
            mesh.update_texture(texture)
            mesh.update_texture(texture)
            mesh.update_texture(texture.copy())
            self.assertEqual(upload.call_count, 1)
            gl.glDeleteTextures.assert_not_called()
            self.assertEqual(mesh.texture_id, 11)
            texture[0, 0] = 0
            mesh.update_texture(texture)
            self.assertEqual(upload.call_count, 2)
            self.assertEqual(mesh.texture_id, 12)
            mesh.update_texture(None)
            self.assertIsNone(mesh.texture_id)
            self.assertIsNone(mesh._texture_image)
            self.assertEqual(gl.glDeleteTextures.call_count, 2)

    def test_texture_flag_on_upload_and_removal(self):
        """Enable uploaded mesh textures and disable them when removed."""
        viewer = ViewerGL.__new__(ViewerGL)
        viewer.objects = {}
        viewer.device = wp.get_device("cpu")
        viewer._qualify = lambda name: name
        viewer._cuda_interop_enabled = lambda flags: False
        points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3, device="cpu")
        indices = wp.array([0, 1, 2], dtype=wp.int32, device="cpu")
        texture = np.full((2, 2, 3), 128, dtype=np.uint8)
        with patch("newton._src.viewer.viewer_gl.MeshGL", _Mesh):
            viewer.log_mesh("mesh", points, indices, texture=texture, roughness=0.7, metallic=0.2)
            self.assertEqual(viewer.objects["mesh"].material, (0.7, 0.2, 0, 1))
            viewer.log_mesh("mesh", points, indices)
            self.assertEqual(viewer.objects["mesh"].material, (0.7, 0.2, 0, 0))


if __name__ == "__main__":
    unittest.main()
