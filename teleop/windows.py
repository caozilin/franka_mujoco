"""Small Windows-only placement helper for the MuJoCo native viewer window."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time


def place_mujoco_viewer_bottom_right() -> bool:
    """Move this process's MuJoCo/Simulate GLFW window to bottom-right, on top.

    Tk owns the control/camera windows, while MuJoCo creates its native GLFW
    window in a worker thread.  Searching by this process ID avoids touching
    unrelated desktop windows.
    """
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    pid = kernel32.GetCurrentProcessId()
    candidate = ctypes.c_void_p()
    fallback = ctypes.c_void_p()
    fallback_area = 0

    class RECT(ctypes.Structure):
        _fields_ = (("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long))

    CALLBACK = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    @CALLBACK
    def find_viewer(hwnd: ctypes.c_void_p, _lparam: ctypes.c_void_p) -> bool:
        nonlocal fallback_area
        window_pid = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(window_pid))
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        title = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, title, len(title))
        title_lower = title.value.lower()
        # MuJoCo's Windows GUI runs in a child interpreter process.  Match
        # this project's model title before applying the PID-only fallback.
        if title_lower == "mujoco : franka panda teleoperation":
            candidate.value = hwnd
            return False
        if window_pid.value != pid:
            return True
        # Recent MuJoCo GLFW builds can expose an empty title.  Ignore our
        # two deliberately named Tk windows and use the largest remaining
        # top-level window in this Python process as a robust fallback.
        if title.value in ("Franka Panda RangedIK Teleoperation", "Panda cameras"):
            return True
        rect = RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        area = max(0, rect.right - rect.left) * max(0, rect.bottom - rect.top)
        if area > fallback_area:
            fallback.value = hwnd
            fallback_area = area
        return True

    for _ in range(20):
        candidate.value = None
        fallback.value = None
        fallback_area = 0
        user32.EnumWindows(find_viewer, 0)
        if candidate.value:
            break
        time.sleep(0.05)
    if not candidate.value:
        candidate.value = fallback.value
    if not candidate.value:
        return False

    work = RECT()
    user32.SystemParametersInfoW(48, 0, ctypes.byref(work), 0)  # SPI_GETWORKAREA
    width = min(1050, work.right - work.left)
    height = min(720, work.bottom - work.top)
    HWND_TOPMOST = -1
    SWP_NOACTIVATE = 0x0010
    user32.SetWindowPos(candidate, HWND_TOPMOST, work.right - width, work.bottom - height, width, height, SWP_NOACTIVATE)
    return True


def schedule_mujoco_viewer_placement() -> None:
    """Handle delayed creation of MuJoCo's child-process GLFW window."""
    def wait_for_viewer() -> None:
        for _ in range(12):
            if place_mujoco_viewer_bottom_right():
                return
            time.sleep(0.25)

    threading.Thread(target=wait_for_viewer, name="mujoco-window-placement", daemon=True).start()
