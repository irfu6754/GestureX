"""Map stable GestureX gestures to simulated action labels."""


GESTURE_ACTIONS = {
    "OPEN_PALM": "PAUSE",
    "FIST": "STOP",
    "PINCH": "SELECT",
    "TWO_FINGER_SCROLL": "SCROLL",
    "UNKNOWN": "NO_ACTION",
}


def map_gesture_to_action(stable_gesture: str) -> str:
    """Return the action label for a stable gesture."""
    return GESTURE_ACTIONS.get(stable_gesture, "NO_ACTION")


class GestureActionMapper:
    """Emit a mapped action only when the stable gesture changes."""

    def __init__(self) -> None:
        # The stabilizer starts at UNKNOWN, so start in the same state and avoid
        # emitting a redundant NO_ACTION message when the webcam first opens.
        self.current_gesture = "UNKNOWN"
        self.active_action = None

    def update(self, stable_gesture: str) -> str | None:
        """Return an action on a gesture transition, or None for a held pose."""
        if stable_gesture == self.current_gesture:
            return None

        self.current_gesture = stable_gesture
        action = map_gesture_to_action(stable_gesture)

        if action == "NO_ACTION":
            # UNKNOWN releases the previous action; a later recognized pose can
            # then trigger its action again.
            self.active_action = None
        else:
            self.active_action = action

        return action
