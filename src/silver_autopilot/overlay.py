"""Optional click-through topmost status badge (Tk, standard library)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes


def _clickthrough_topmost(window_id: int) -> None:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    try:
        get_long = user32.GetWindowLongPtrW
        set_long = user32.SetWindowLongPtrW
        get_long.restype = ctypes.c_ssize_t
        set_long.restype = ctypes.c_ssize_t
    except AttributeError:  # 32-bit fallback
        get_long = user32.GetWindowLongW
        set_long = user32.SetWindowLongW
    get_long.argtypes = [wintypes.HWND, ctypes.c_int]
    set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    hwnd = user32.GetAncestor(window_id, 2) or window_id  # GA_ROOT
    ex_style = int(get_long(hwnd, -20))  # GWL_EXSTYLE
    ex_style |= 0x00000020  # WS_EX_TRANSPARENT
    ex_style |= 0x00080000  # WS_EX_LAYERED
    ex_style |= 0x08000000  # WS_EX_NOACTIVATE
    ex_style |= 0x00000080  # WS_EX_TOOLWINDOW
    set_long(hwnd, -20, ex_style)
    # HWND_TOPMOST, NOMOVE|NOSIZE|NOACTIVATE|FRAMECHANGED
    user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0002 | 0x0001 | 0x0010 | 0x0020)


class StatusOverlay:
    """Borderless one-line badge at top-center, below the performance strip.

    The window is click-through and never activates, so the game keeps focus.
    All methods must be called from the thread that created the overlay.
    """

    WIDTH = 950
    HEIGHT = 36
    TOP = 26

    TONES = {
        "off": ("#1b2027", "#8e99a8"),
        "waiting": ("#3a2d14", "#ffe3a3"),
        "active": ("#103829", "#bcffd8"),
        "warn": ("#4a2a12", "#ffd2a6"),
        "emergency": ("#4b171b", "#ffc1c7"),
        "ended": ("#243449", "#c6e2ff"),
    }

    def __init__(self, width: int, height: int, *, enabled: bool = True) -> None:
        self._text = ""
        self._tone = "off"
        self._enabled = enabled
        self._root = None
        self._label = None
        if not enabled:
            return
        try:
            import tkinter as tk

            self._tk = tk
            root = tk.Tk()
            self._root = root
            root.title("Silver City Autopilot Status")
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            try:
                root.attributes("-alpha", 0.93)
            except tk.TclError:
                pass
            x = max(0, (width - self.WIDTH) // 2)
            root.geometry(f"{self.WIDTH}x{self.HEIGHT}+{x}+{self.TOP}")
            root.configure(bg=self.TONES["off"][0])
            label = tk.Label(
                root,
                text="",
                anchor="w",
                justify="left",
                padx=14,
                pady=0,
                font=("Microsoft YaHei UI", 11),
                bg=self.TONES["off"][0],
                fg=self.TONES["off"][1],
            )
            label.pack(fill="both", expand=True)
            self._label = label
            root.update_idletasks()
            _clickthrough_topmost(int(root.winfo_id()))
            root.update()
        except Exception:
            # The CLI remains fully usable with console/log feedback only.
            self._root = None
            self._label = None
            self._enabled = False

    @property
    def available(self) -> bool:
        return self._root is not None

    def set(self, text: str, tone: str = "off") -> None:
        if self._root is None or self._label is None:
            return
        if text == self._text and tone == self._tone:
            return
        background, foreground = self.TONES.get(tone, self.TONES["off"])
        try:
            self._text = text
            self._tone = tone
            self._label.configure(text=text, bg=background, fg=foreground)
            self._root.configure(bg=background)
            self._root.update_idletasks()
        except Exception:
            self._root = None

    def close(self) -> None:
        if self._root is not None:
            try:
                self._root.destroy()
            except Exception:
                pass
            self._root = None
            self._label = None
