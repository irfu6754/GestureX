"""Move the mouse pointer from an index fingertip while OPEN_PALM is active."""


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def map_normalized_to_screen(
    point: tuple[float, float],
    neutral_point: tuple[float, float],
    cursor_origin: tuple[float, float],
    screen_size: tuple[int, int],
    sensitivity: float = 1.0,
    invert_horizontal: bool = False,
) -> tuple[float, float]:
    """Map a normalized camera point to a screen point relative to calibration.

    The camera point and neutral point use MediaPipe's normalized x/y values.
    Coordinates outside the camera frame are clamped before mapping.
    """
    screen_width, screen_height = screen_size
    if screen_width < 1 or screen_height < 1:
        raise ValueError("screen dimensions must be positive")
    if sensitivity <= 0:
        raise ValueError("sensitivity must be greater than zero")

    camera_x = _clamp(point[0], 0.0, 1.0)
    camera_y = _clamp(point[1], 0.0, 1.0)
    neutral_x = _clamp(neutral_point[0], 0.0, 1.0)
    neutral_y = _clamp(neutral_point[1], 0.0, 1.0)

    horizontal_direction = -1.0 if invert_horizontal else 1.0
    target_x = (
        cursor_origin[0]
        + horizontal_direction * (camera_x - neutral_x) * (screen_width - 1) * sensitivity
    )
    target_y = cursor_origin[1] + (camera_y - neutral_y) * (screen_height - 1) * sensitivity

    return (
        _clamp(target_x, 0.0, screen_width - 1),
        _clamp(target_y, 0.0, screen_height - 1),
    )


class CursorController:
    """Calibrate, smooth, and safely gate pointer movement by gesture state."""

    def __init__(
        self,
        sensitivity: float = 1.0,
        smoothing: float = 0.60,
        dead_zone: float = 4.0,
        invert_horizontal: bool = False,
        pyautogui_module=None,
    ) -> None:
        if sensitivity <= 0:
            raise ValueError("sensitivity must be greater than zero")
        if not 0 < smoothing <= 1:
            raise ValueError("smoothing must be in the range (0, 1]")
        if dead_zone < 0:
            raise ValueError("dead_zone cannot be negative")

        # Import lazily so unit tests can supply a mock and importing this module
        # never moves the real pointer.
        if pyautogui_module is None:
            import pyautogui as pyautogui_module

        self._mouse = pyautogui_module
        size = self._mouse.size()
        self.screen_size = (int(size[0]), int(size[1]))
        if self.screen_size[0] < 3 or self.screen_size[1] < 3:
            raise ValueError("screen must be at least 3 by 3 pixels")

        self.sensitivity = sensitivity
        self.smoothing = smoothing
        self.dead_zone = dead_zone
        self.invert_horizontal = invert_horizontal
        self.active = False
        self._neutral_point = None
        self._cursor_origin = None
        self._last_target = None
        self._smoothed_position = None
        self.position = self._read_mouse_position()

    def _read_mouse_position(self) -> tuple[int, int]:
        position = self._mouse.position()
        if hasattr(position, "x") and hasattr(position, "y"):
            return int(position.x), int(position.y)
        return int(position[0]), int(position[1])

    def _activate(self, fingertip: tuple[float, float]) -> None:
        """Calibrate this hand point to the pointer's current location."""
        self._neutral_point = (
            _clamp(fingertip[0], 0.0, 1.0),
            _clamp(fingertip[1], 0.0, 1.0),
        )
        self._cursor_origin = self._read_mouse_position()
        self.position = self._cursor_origin
        self._last_target = tuple(map(float, self._cursor_origin))
        self._smoothed_position = tuple(map(float, self._cursor_origin))
        self.active = True

    def deactivate(self) -> None:
        """Stop cursor updates and discard calibration for the next activation."""
        self.active = False
        self._neutral_point = None
        self._cursor_origin = None
        self._last_target = None
        self._smoothed_position = None

    def process_frame(
        self,
        raw_gesture: str,
        stable_gesture: str,
        fingertip: tuple[float, float] | None,
        hand_present: bool = True,
    ) -> tuple[int, int]:
        """Update the pointer only while both raw and stable gestures are OPEN_PALM.

        A raw FIST, PINCH, UNKNOWN, or missing hand disables movement at once,
        even while the three-frame stabilizer is still holding OPEN_PALM.
        """
        can_move = (
            hand_present
            and fingertip is not None
            and stable_gesture == "OPEN_PALM"
            and raw_gesture == "OPEN_PALM"
        )
        if not can_move:
            self.deactivate()
            return self.position

        if not self.active:
            self._activate(fingertip)

        target_x, target_y = map_normalized_to_screen(
            fingertip,
            self._neutral_point,
            self._cursor_origin,
            self.screen_size,
            self.sensitivity,
            self.invert_horizontal,
        )

        # Keep the pointer away from the screen's exact corners, where
        # PyAutoGUI's fail-safe can intentionally stop automation.
        target_x = _clamp(target_x, 1.0, self.screen_size[0] - 2.0)
        target_y = _clamp(target_y, 1.0, self.screen_size[1] - 2.0)

        # Ignore tiny movement per axis; larger intentional movement is still
        # measured from the calibrated neutral hand point.
        last_x, last_y = self._last_target
        if abs(target_x - last_x) < self.dead_zone:
            target_x = last_x
        if abs(target_y - last_y) < self.dead_zone:
            target_y = last_y
        self._last_target = (target_x, target_y)

        smooth_x, smooth_y = self._smoothed_position
        smooth_x += self.smoothing * (target_x - smooth_x)
        smooth_y += self.smoothing * (target_y - smooth_y)
        self._smoothed_position = (smooth_x, smooth_y)
        new_position = (round(smooth_x), round(smooth_y))

        if new_position != self.position:
            # PyAutoGUI normally pauses 0.1 seconds after each call. Disabling
            # only this call's pause avoids adding latency to every webcam frame.
            self._mouse.moveTo(*new_position, _pause=False)
            self.position = new_position

        return self.position
