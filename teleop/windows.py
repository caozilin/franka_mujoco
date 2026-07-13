"""Windows placement for this project's native MuJoCo viewer window."""

from __future__ import annotations

import ctypes
import sys
import threading
import time


_VIEWER_TITLE = "MuJoCo : Franka Panda teleoperation"
_SPI_GETWORKAREA = 48
# Explicitly remove any previous topmost state while retaining the requested
# initial bottom-right placement.  Other desktop applications should always
# be able to cover the simulator.
_HWND_NOTOPMOST = ctypes.c_void_p(-2)
_SWP_NOACTIVATE = 0x0010


class _RECT(ctypes.Structure):
    _fields_ = (("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long))


def place_mujoco_viewer_bottom_right() -> bool:
    """Place the child-process MuJoCo viewer at the work area's bottom-right."""
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    # Explicit pointer-sized signatures are important on 64-bit Windows.
    user32.FindWindowW.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p)
    user32.FindWindowW.restype = ctypes.c_void_p
    user32.SetWindowPos.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint)
    user32.SetWindowPos.restype = ctypes.c_bool
    user32.SystemParametersInfoW.argtypes = (ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(_RECT), ctypes.c_uint)
    user32.SystemParametersInfoW.restype = ctypes.c_bool

    hwnd = user32.FindWindowW(None, _VIEWER_TITLE)
    if not hwnd:
        return False
    work = _RECT()
    if not user32.SystemParametersInfoW(_SPI_GETWORKAREA, 0, ctypes.byref(work), 0):
        return False
    width = min(1050, work.right - work.left)
    height = min(720, work.bottom - work.top)
    return bool(user32.SetWindowPos(ctypes.c_void_p(hwnd), _HWND_NOTOPMOST, work.right - width, work.bottom - height, width, height, _SWP_NOACTIVATE))


def schedule_mujoco_viewer_placement() -> None:
    """Retry while MuJoCo creates its separate GUI-process window."""
    def wait_for_viewer() -> None:
        for _ in range(60):  # up to 15 seconds
            if place_mujoco_viewer_bottom_right():
                return
            time.sleep(0.25)

    threading.Thread(target=wait_for_viewer, name="mujoco-window-placement", daemon=True).start()
