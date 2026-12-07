# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check that hidden GUI windows cannot retain scene input capture."""

import unittest
from types import SimpleNamespace

from newton._src.viewer.viewer_gui import ViewerGui


class TestViewerInput(unittest.TestCase):
    def setUp(self):
        """Retain ImGui's capture flags as when hiding a hovered panel."""
        self.gui = ViewerGui.__new__(ViewerGui)
        self.gui._viewer = SimpleNamespace(show_ui=True)
        self.gui._loading_splash_active = False
        self.gui.ui = SimpleNamespace(
            is_available=True,
            io=SimpleNamespace(want_capture_mouse=True, want_capture_keyboard=True),
            is_capturing=lambda: True,
        )

    def test_hidden_panel_releases_mouse_and_keyboard_capture(self):
        """Allow scene picking, camera movement and hotkeys after hiding the UI."""
        self.gui.show_ui = False
        self.assertFalse(self.gui.should_ignore_mouse_input())
        self.assertFalse(self.gui.should_ignore_keyboard_input())
        self.assertFalse(self.gui.is_capturing())

    def test_visible_panel_keeps_input_capture(self):
        """Protect controls from scene drags while their window is shown."""
        self.assertTrue(self.gui.should_ignore_mouse_input())
        self.assertTrue(self.gui.should_ignore_keyboard_input())
        self.assertTrue(self.gui.is_capturing())

    def test_loading_overlay_keeps_input_capture(self):
        """Protect the visible loading overlay even with the sidebar hidden."""
        self.gui.show_ui = False
        self.gui._loading_splash_active = True
        self.assertTrue(self.gui.should_ignore_mouse_input())
        self.assertTrue(self.gui.should_ignore_keyboard_input())
        self.assertTrue(self.gui.is_capturing())


if __name__ == "__main__":
    unittest.main()
