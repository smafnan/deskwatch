"""Global Ctrl+Alt+P pause/resume hotkey.

On macOS this needs Accessibility permission for whatever runs Python. If the OS
refuses, we log a warning and carry on: the dashboard's pause button and
`deskwatch pause` do the same job, so a missing hotkey is never fatal.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

log = logging.getLogger(__name__)

COMBO = "<ctrl>+<alt>+p"


class NullHotkey:
    """Stands in when the hotkey is switched off (`hotkey_enabled: false`)."""

    active = False

    def start(self) -> None:
        log.info("hotkey disabled in config")

    def stop(self) -> None:
        pass


class HotkeyListener:
    def __init__(self, on_toggle: Callable[[], None]) -> None:
        self.on_toggle = on_toggle
        self._listener = None
        self.active = False

    def start(self) -> None:
        try:
            from pynput import keyboard
        except Exception:
            log.warning("pynput unavailable; Ctrl+Alt+P disabled (use the dashboard button)")
            return

        def _fire() -> None:
            try:
                self.on_toggle()
            except Exception:
                log.exception("hotkey handler failed")

        try:
            self._listener = keyboard.GlobalHotKeys({COMBO: _fire})
            self._listener.daemon = True
            self._listener.start()
            self.active = True
            log.info("hotkey %s registered", COMBO)
        except Exception:
            log.warning(
                "could not register %s (another app may own it, or macOS "
                "Accessibility permission is not granted). The dashboard pause "
                "button still works.",
                COMBO,
                exc_info=True,
            )
            self._listener = None
            self.active = False

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                log.debug("hotkey stop failed", exc_info=True)
            self._listener = None
        self.active = False
