# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared gallery mouse events; callbacks always resolve the current scene."""

import weakref


class ShowcaseControls:
    """Mix in picking, focus-loss release and reset without retaining GL owners."""

    drag_buttons = (1,)

    def _init_interaction(self):
        self.mouse_dragging = False
        self._drag_button = 0
        if not hasattr(self.viewer, "renderer"):
            return
        if getattr(self, "_interaction_installed", False):
            return
        self._interaction_installed = True

        def weak_handler(method):
            reference = weakref.WeakMethod(method)

            def dispatch(*args):
                callback = reference()
                return None if callback is None else callback(*args)

            return dispatch

        self.viewer.renderer.window.push_handlers(
            on_mouse_press=weak_handler(self._mouse_press),
            on_mouse_drag=weak_handler(self._mouse_drag),
            on_mouse_release=weak_handler(self._mouse_release),
            on_deactivate=weak_handler(self._release_mouse),
            on_key_press=weak_handler(self._key_press),
        )

    def _screen_ray(self, x, y):
        window = self.viewer.renderer.window
        w, h = window.get_size()
        fw, fh = window.get_framebuffer_size()
        return self.viewer.camera.get_world_ray(float(x) * fw / max(w, 1), float(y) * fh / max(h, 1))

    def _mouse_press(self, x, y, button, modifiers):
        scene = self.scene
        if button not in self.drag_buttons or scene is None or scene.picking is None:
            return None
        gui = getattr(self.viewer, "gui", None)
        if gui is not None and gui.should_ignore_mouse_input():
            return None
        self.mouse_dragging = True
        self._drag_button = button
        scene.pick(scene.state, *self._screen_ray(x, y))
        if scene.picking.is_picking():
            body = int(scene.picking.pick_body.numpy()[0])
            callback = getattr(self, "_select_instance", None)
            if callback is not None:
                callback(int(scene.owner[body]))
        return True

    def _mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        if not self.mouse_dragging or not buttons & self._drag_button:
            return None
        # Consumed drags still update UI hover coordinates, without starting
        # an ImGui click or the viewer's default right-button pick.
        self.viewer.renderer.window.dispatch_event("on_mouse_motion", x, y, dx, dy)
        scene = self.scene
        if scene is not None and scene.picking is not None and scene.picking.is_picking():
            scene.picking.update(*self._screen_ray(x, y))
        return True

    def _mouse_release(self, x, y, button, modifiers):
        if button != self._drag_button or not self.mouse_dragging:
            return None
        self._release_mouse()
        return True

    def _release_mouse(self):
        self.mouse_dragging = False
        self._drag_button = 0
        scene = getattr(self, "scene", None)
        if scene is not None and scene.picking is not None:
            scene.picking.release()

    def reset_instances(self):
        """Restore all displayed instances and clear any held mouse spring."""
        self._release_mouse()
        if self.scene is not None:
            self.scene.reset()
            self.dirty.update(range(len(self.items)))

    def _key_press(self, symbol, modifiers):
        import pyglet  # noqa: PLC0415

        if symbol != pyglet.window.key.R:
            return None
        gui = getattr(self.viewer, "gui", None)
        if gui is not None and gui.is_keyboard_capturing():
            return None
        self.reset_instances()
        return True
