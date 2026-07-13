"""Small Windows-only placement helper for the MuJoCo native viewer window."""

from __future__ import annotations

import ctypes
import os
import sys
import time


def place_mujoco_viewer_bottom_right() -> None:
    """Move this process's MuJoCo/Simulate GLFW window to bottom-right, on top.

    Tk owns the control/camera windows, while MuJoCo creates its native GLFW
    window in a worker thread.  Searching by this process ID avoids touching
    unrelated desktop windows.
    """
    if sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    pid = kernel32.GetCurrentProcessId()
    candidate = ctypes.c_void_p()

    CALLBACK = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    @CALLBACK
    def find_viewer(hwnd: ctypes.c_void_p, _lparam: ctypes.c_void_p) -> bool:
        window_pid = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(window_pid))
        if window_pid.value != pid or not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        title = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, title, len(title))
        if "mujoco" in title.value.lower() or "simulate" in title.value.lower():
            candidate.value = hwnd
            return False
        return True

    for _ in range(20):
        candidate.value = None
        user32.EnumWindows(find_viewer, 0)
        if candidate.value:
            break
        time.sleep(0.05)
    if not candidate.value:
        return

    class RECT(ctypes.Structure):
        _fields_ = (("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long))

    work = RECT()
    user32.SystemParametersInfoW(48, 0, ctypes.byref(work), 0)  # SPI_GETWORKAREA
    width = min(1050, work.right - work.left)
    height = min(720, work.bottom - work.top)
    HWND_TOPMOST = -1
    SWP_NOACTIVATE = 0x0010
    user32.SetWindowPos(candidate, HWND_TOPMOST, work.right - width, work.bottom - height, width, height, SWP_NOACTIVATE)
