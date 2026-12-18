"""Small, dependency-free Windows input/focus helpers.

All coordinates exposed here are physical desktop pixels. Call
``enable_dpi_awareness`` before mixing window bounds with mouse positions.
"""

from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from typing import Final

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

ULONG_PTR = ctypes.c_size_t

INPUT_MOUSE: Final = 0
INPUT_KEYBOARD: Final = 1

KEYEVENTF_KEYUP: Final = 0x0002
KEYEVENTF_EXTENDEDKEY: Final = 0x0001
KEYEVENTF_SCANCODE: Final = 0x0008

MOUSEEVENTF_LEFTDOWN: Final = 0x0002
MOUSEEVENTF_LEFTUP: Final = 0x0004
MOUSEEVENTF_RIGHTDOWN: Final = 0x0008
MOUSEEVENTF_RIGHTUP: Final = 0x0010
MOUSEEVENTF_MIDDLEDOWN: Final = 0x0020
MOUSEEVENTF_MIDDLEUP: Final = 0x0040

SW_RESTORE: Final = 9


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", INPUT_UNION)]


user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT
user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
user32.MapVirtualKeyW.restype = wintypes.UINT
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
user32.AttachThreadInput.restype = wintypes.BOOL
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL
user32.BringWindowToTop.argtypes = [wintypes.HWND]
user32.BringWindowToTop.restype = wintypes.BOOL
user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
user32.SetCursorPos.restype = wintypes.BOOL
user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
user32.GetCursorPos.restype = wintypes.BOOL
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.restype = ctypes.c_int
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowRect.restype = wintypes.BOOL
user32.IsWindow.argtypes = [wintypes.HWND]
user32.IsWindow.restype = wintypes.BOOL
user32.EnumWindows.argtypes = [ctypes.c_void_p, wintypes.LPARAM]
user32.EnumWindows.restype = wintypes.BOOL
kernel32.GetCurrentThreadId.restype = wintypes.DWORD


VK: Final[dict[str, int]] = {
    "back": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "alt": 0x12,
    "esc": 0x1B,
    "space": 0x20,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "0": 0x30,
    "1": 0x31,
    "2": 0x32,
    "3": 0x33,
    "4": 0x34,
    "5": 0x35,
    "6": 0x36,
    "7": 0x37,
    "8": 0x38,
    "9": 0x39,
    "a": 0x41,
    "b": 0x42,
    "c": 0x43,
    "d": 0x44,
    "e": 0x45,
    "f": 0x46,
    "g": 0x47,
    "h": 0x48,
    "i": 0x49,
    "j": 0x4A,
    "k": 0x4B,
    "l": 0x4C,
    "m": 0x4D,
    "n": 0x4E,
    "o": 0x4F,
    "p": 0x50,
    "q": 0x51,
    "r": 0x52,
    "s": 0x53,
    "t": 0x54,
    "u": 0x55,
    "v": 0x56,
    "w": 0x57,
    "x": 0x58,
    "y": 0x59,
    "z": 0x5A,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
}

_EXTENDED_KEYS: Final = {
    "left",
    "up",
    "right",
    "down",
    "insert",
    "delete",
    "home",
    "end",
    "pageup",
    "pagedown",
}


def enable_dpi_awareness() -> None:
    """Make Win32 coordinates match physical desktop pixels.

    The call may fail when awareness was already set by the process manifest;
    that is harmless for this small tool.
    """

    try:
        ctx = ctypes.c_void_p(0xFFFFFFFFFFFFFFFC)  # PER_MONITOR_AWARE_V2
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        user32.SetProcessDpiAwarenessContext(ctx)
    except (AttributeError, OSError):
        pass


def screen_size() -> tuple[int, int]:
    enable_dpi_awareness()
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def cursor_position() -> tuple[int, int]:
    point = wintypes.POINT()
    if not user32.GetCursorPos(ctypes.byref(point)):
        raise ctypes.WinError(ctypes.get_last_error())
    return point.x, point.y


def move_cursor(x: int, y: int) -> None:
    if not user32.SetCursorPos(int(x), int(y)):
        raise ctypes.WinError(ctypes.get_last_error())


def foreground_window() -> int:
    return int(user32.GetForegroundWindow() or 0)


def key_is_down(key: str | int) -> bool:
    vk = key if isinstance(key, int) else vk_for(key)
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


class HotkeyPoller:
    """Edge-detect physical F8/F9 state with no blocking message loop."""

    def __init__(self, toggle_key: str = "f8", stop_key: str = "f9") -> None:
        self._toggle_vk = vk_for(toggle_key)
        self._stop_vk = vk_for(stop_key)
        self._toggle_was_down = False
        self._stop_was_down = False

    def poll(self) -> tuple[bool, bool]:
        toggle_down = bool(user32.GetAsyncKeyState(self._toggle_vk) & 0x8000)
        stop_down = bool(user32.GetAsyncKeyState(self._stop_vk) & 0x8000)
        toggle_pressed = toggle_down and not self._toggle_was_down
        stop_pressed = stop_down and not self._stop_was_down
        self._toggle_was_down = toggle_down
        self._stop_was_down = stop_down
        return toggle_pressed, stop_pressed


def window_rect(hwnd: int) -> tuple[int, int, int, int]:
    enable_dpi_awareness()
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)


def is_window(hwnd: int) -> bool:
    """True while the given window handle still exists (visible or not)."""

    return bool(user32.IsWindow(int(hwnd)))


def find_window_by_title(substring: str) -> int | None:
    """Find the first visible top-level window whose title contains substring."""

    needle = substring.casefold()
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = int(user32.GetWindowTextLengthW(hwnd))
        if length <= 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        if needle in buffer.value.casefold():
            found.append(int(hwnd))
            return False
        return True

    user32.EnumWindows(ctypes.cast(callback, ctypes.c_void_p), 0)
    return found[0] if found else None


def focus_window(hwnd: int) -> bool:
    """Bring a game window to the foreground.

    Only for explicit dev/test commands where the user asked the agent to drive
    the game. The long-running autopilot never calls this automatically.
    """

    hwnd = int(hwnd)
    if foreground_window() == hwnd:
        return True

    fg = user32.GetForegroundWindow()
    fg_pid = wintypes.DWORD()
    target_pid = wintypes.DWORD()
    fg_thread = int(user32.GetWindowThreadProcessId(fg, ctypes.byref(fg_pid)))
    target_thread = int(user32.GetWindowThreadProcessId(hwnd, ctypes.byref(target_pid)))
    current_thread = int(kernel32.GetCurrentThreadId())
    attached_fg = bool(user32.AttachThreadInput(current_thread, fg_thread, True))
    attached_target = bool(user32.AttachThreadInput(current_thread, target_thread, True))
    try:
        user32.ShowWindow(hwnd, SW_RESTORE)
        user32.BringWindowToTop(hwnd)
        ok = bool(user32.SetForegroundWindow(hwnd))
        time.sleep(0.15)
        return ok and foreground_window() == hwnd
    finally:
        if attached_target:
            user32.AttachThreadInput(current_thread, target_thread, False)
        if attached_fg:
            user32.AttachThreadInput(current_thread, fg_thread, False)


def _mouse_input(flags: int, data: int = 0) -> INPUT:
    item = INPUT(type=INPUT_MOUSE)
    item.u.mi = MOUSEINPUT(0, 0, data, flags, 0, 0)
    return item


def _key_input(vk: int, flags: int) -> INPUT:
    scan = int(user32.MapVirtualKeyW(vk, 0)) & 0xFF
    item = INPUT(type=INPUT_KEYBOARD)
    item.u.ki = KEYBDINPUT(0, scan, flags | KEYEVENTF_SCANCODE, 0, 0)
    return item


def _send(*items: INPUT) -> None:
    array = (INPUT * len(items))(*items)
    sent = user32.SendInput(len(items), array, ctypes.sizeof(INPUT))
    if sent != len(items):
        raise ctypes.WinError(ctypes.get_last_error())


def vk_for(key: str) -> int:
    lookup = str(key).lower()
    if lookup in VK:
        return VK[lookup]
    if len(lookup) == 1:
        code = ord(lookup)
        if 0x30 <= code <= 0x7A:
            return code
    raise KeyError(f"Unsupported key: {key!r}")


class InputBackend:
    """Tracks held inputs so emergency stop can always release them."""

    def __init__(self) -> None:
        self._keys: set[int] = set()
        self._mouse: set[str] = set()

    @property
    def held_keys(self) -> frozenset[int]:
        return frozenset(self._keys)

    @property
    def held_mouse(self) -> frozenset[str]:
        return frozenset(self._mouse)

    def key_down(self, key: str | int) -> None:
        vk = key if isinstance(key, int) else vk_for(key)
        if vk in self._keys:
            return
        _send(_key_input(vk, 0))
        self._keys.add(vk)

    def key_up(self, key: str | int) -> None:
        vk = key if isinstance(key, int) else vk_for(key)
        if vk not in self._keys:
            return
        try:
            _send(_key_input(vk, KEYEVENTF_KEYUP))
        finally:
            self._keys.discard(vk)

    def tap(self, key: str | int, hold: float = 0.045) -> None:
        self.key_down(key)
        time.sleep(max(0.0, hold))
        self.key_up(key)

    def _mouse_down(self, button: str) -> None:
        if button in self._mouse:
            return
        flag = {
            "left": MOUSEEVENTF_LEFTDOWN,
            "right": MOUSEEVENTF_RIGHTDOWN,
            "middle": MOUSEEVENTF_MIDDLEDOWN,
        }[button]
        _send(_mouse_input(flag))
        self._mouse.add(button)

    def _mouse_up(self, button: str) -> None:
        if button not in self._mouse:
            return
        flag = {
            "left": MOUSEEVENTF_LEFTUP,
            "right": MOUSEEVENTF_RIGHTUP,
            "middle": MOUSEEVENTF_MIDDLEUP,
        }[button]
        try:
            _send(_mouse_input(flag))
        finally:
            self._mouse.discard(button)

    def mouse_down(self, button: str = "left") -> None:
        self._mouse_down(button)

    def mouse_up(self, button: str = "left") -> None:
        self._mouse_up(button)

    def click(
        self,
        x: int | None = None,
        y: int | None = None,
        button: str = "left",
        hold: float = 0.055,
    ) -> None:
        if x is not None and y is not None:
            move_cursor(x, y)
            time.sleep(0.04)
        self._mouse_down(button)
        time.sleep(max(0.0, hold))
        self._mouse_up(button)

    def release_all(self) -> None:
        errors: list[BaseException] = []
        for vk in list(self._keys):
            try:
                _send(_key_input(vk, KEYEVENTF_KEYUP))
            except BaseException as exc:  # keep releasing the rest
                errors.append(exc)
            finally:
                self._keys.discard(vk)
        for button in list(self._mouse):
            try:
                self._mouse_up(button)
            except BaseException as exc:
                errors.append(exc)
        if errors:
            raise errors[0]
