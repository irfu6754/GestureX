"""Tests for webcam-to-screen cursor control using a mocked PyAutoGUI API."""

import unittest
from unittest.mock import Mock

from src.cursor_controller import CursorController, map_normalized_to_screen


def make_controller(
    *, sensitivity=1.0, smoothing=0.60, dead_zone=0.0, invert_horizontal=False
):
    """Create a controller that cannot move the real system pointer."""
    mouse = Mock()
    mouse.size.return_value = (1000, 800)
    mouse.position.return_value = (500, 400)
    controller = CursorController(
        sensitivity=sensitivity,
        smoothing=smoothing,
        dead_zone=dead_zone,
        invert_horizontal=invert_horizontal,
        pyautogui_module=mouse,
    )
    return controller, mouse


class CursorControllerTests(unittest.TestCase):
    def test_horizontal_mapping_matches_frame_direction_and_vertical_is_unchanged(self):
        neutral = (0.5, 0.5)
        origin = (500, 400)
        screen = (1000, 800)

        right = map_normalized_to_screen((0.6, 0.5), neutral, origin, screen)
        left = map_normalized_to_screen((0.4, 0.5), neutral, origin, screen)
        up = map_normalized_to_screen((0.5, 0.4), neutral, origin, screen)
        down = map_normalized_to_screen((0.5, 0.6), neutral, origin, screen)
        horizontal_inverted = map_normalized_to_screen(
            (0.6, 0.5), neutral, origin, screen, invert_horizontal=True
        )

        self.assertGreater(right[0], origin[0])
        self.assertLess(left[0], origin[0])
        self.assertLess(up[1], origin[1])
        self.assertGreater(down[1], origin[1])
        self.assertEqual(right[1], horizontal_inverted[1])
        self.assertLess(horizontal_inverted[0], origin[0])

    def test_camera_and_screen_boundaries_are_clamped(self):
        mapped = map_normalized_to_screen(
            (1.5, -0.5), (0.5, 0.5), (500, 400), (1000, 800)
        )
        self.assertEqual(mapped, (999, 0.5))

        controller, mouse = make_controller(smoothing=1.0)
        controller.process_frame("OPEN_PALM", "OPEN_PALM", (0.5, 0.5))
        position = controller.process_frame(
            "OPEN_PALM", "OPEN_PALM", (1.5, -0.5), hand_present=True
        )
        self.assertEqual(position, (998, 1))
        mouse.moveTo.assert_called_once_with(998, 1, _pause=False)

    def test_activation_calibrates_without_an_initial_jump(self):
        controller, mouse = make_controller()
        controller.process_frame("OPEN_PALM", "OPEN_PALM", (0.2, 0.3))
        self.assertTrue(controller.active)
        mouse.moveTo.assert_not_called()

        # The next point is still relative to the calibrated neutral. X now
        # follows the captured frame direction, and Y retains its old behavior.
        position = controller.process_frame("OPEN_PALM", "OPEN_PALM", (0.3, 0.4))
        self.assertGreater(position[0], 500)
        self.assertGreater(position[1], 400)
        mouse.moveTo.assert_called_once_with(*position, _pause=False)
        # PyAutoGUI is queried once at construction and once at activation;
        # staying OPEN_PALM does not recalibrate every frame.
        self.assertEqual(mouse.position.call_count, 2)

    def test_smoothing_limits_each_pointer_step(self):
        controller, mouse = make_controller(smoothing=0.5)
        controller.process_frame("OPEN_PALM", "OPEN_PALM", (0.5, 0.5))
        position = controller.process_frame("OPEN_PALM", "OPEN_PALM", (0.7, 0.5))

        # The unsmoothed target is about x=700; one half-strength step is about
        # x=600, while the vertical coordinate stays at its origin.
        self.assertEqual(position, (600, 400))
        mouse.moveTo.assert_called_once_with(600, 400, _pause=False)

    def test_default_smoothing_is_more_responsive_but_still_smooth(self):
        controller, _ = make_controller()
        self.assertEqual(controller.smoothing, 0.60)

    def test_dead_zone_ignores_tiny_movement(self):
        controller, mouse = make_controller(dead_zone=5.0)
        controller.process_frame("OPEN_PALM", "OPEN_PALM", (0.5, 0.5))
        controller.process_frame("OPEN_PALM", "OPEN_PALM", (0.503, 0.5))
        mouse.moveTo.assert_not_called()

    def test_fist_pinch_and_unknown_disable_movement_immediately(self):
        for gesture in ("FIST", "PINCH", "UNKNOWN"):
            with self.subTest(gesture=gesture):
                controller, mouse = make_controller()
                controller.process_frame("OPEN_PALM", "OPEN_PALM", (0.5, 0.5))
                self.assertTrue(controller.active)

                # A raw disallowed gesture disables movement even if the
                # three-frame stabilizer has not changed from OPEN_PALM yet.
                controller.process_frame(gesture, "OPEN_PALM", (0.8, 0.8))
                self.assertFalse(controller.active)
                mouse.moveTo.assert_not_called()

    def test_hand_disappearance_disables_movement(self):
        controller, mouse = make_controller()
        controller.process_frame("OPEN_PALM", "OPEN_PALM", (0.5, 0.5))
        controller.process_frame(
            "UNKNOWN", "OPEN_PALM", None, hand_present=False
        )
        self.assertFalse(controller.active)
        mouse.moveTo.assert_not_called()

    def test_inactive_controller_sends_no_pointer_updates(self):
        controller, mouse = make_controller()
        controller.process_frame("FIST", "FIST", (0.9, 0.9))
        self.assertFalse(controller.active)
        mouse.moveTo.assert_not_called()


if __name__ == "__main__":
    unittest.main()
