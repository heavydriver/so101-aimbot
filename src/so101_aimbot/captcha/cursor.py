"""Locate the large #FF00BF pointer in a display grab.

mss copies the framebuffer and leaves the Windows cursor out, so a display
frame is painted with the live system cursor before the color check. The
click point is that cursor's hotspot, and only if the magenta blob covers it.
"""

from __future__ import annotations

import sys
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from so101_aimbot.captcha.settings import resolve_config
from so101_aimbot.perception.camera import Camera
from so101_aimbot.types import CursorState

_DPI_READY = False
_WIN32_READY = False


def ensure_dpi_aware() -> None:
    """Make this process see physical pixels, so the cursor lines up with mss."""
    global _DPI_READY
    if _DPI_READY or sys.platform != "win32":
        _DPI_READY = True
        return
    _DPI_READY = True
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    try:
        # PER_MONITOR_AWARE_V2. Physical pixels then match an mss grab.
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        shcore = ctypes.windll.shcore
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def grab_with_cursor(camera: Camera) -> tuple[NDArray[np.uint8], CursorState | None]:
    """Grab one frame. Display grabs include the system cursor and its hotspot."""
    frame = camera.read_latest()
    if camera.source != "display":
        return frame, None
    return paint_system_cursor(frame, camera.origin)


def paint_system_cursor(
    frame: NDArray[np.uint8],
    origin: tuple[int, int],
) -> tuple[NDArray[np.uint8], CursorState | None]:
    """Draw the Windows cursor onto a copy of `frame`.

    `origin` is the grab's top-left in screen pixels. The returned hotspot is
    in frame pixels, or None when the pointer is off this monitor. Non-Windows
    returns the copy and None.
    """
    painted = frame.copy()
    if sys.platform != "win32":
        return painted, None
    ensure_dpi_aware()
    try:
        return _paint_windows_cursor(painted, origin)
    except Exception as error:  # noqa: BLE001
        print(f"cursor paint failed: {error}")
        return painted, None


def locate_cursor(
    frame: NDArray[np.uint8],
    *,
    hotspot: CursorState | None = None,
    config: dict[str, Any] | None = None,
) -> CursorState | None:
    """Return the click point of the large #FF00BF pointer.

    With an OS hotspot, that point is returned only when the blob covers it
    (plus a small margin for the tip). Without one, the blob centroid is the
    click point, which is what synthetic frames use.
    """
    cfg = resolve_config(config)
    mask = _magenta_mask(frame, cfg)
    blob = _largest_blob(mask, int(cfg["min_cursor_area_px"]))
    if blob is None:
        return None
    component, centroid = blob
    if hotspot is None:
        return centroid

    margin = max(0, int(cfg["cursor_cover_margin_px"]))
    cover = component
    if margin:
        ksize = margin * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        cover = cv2.dilate(component, kernel)
    ix, iy = int(round(hotspot.x)), int(round(hotspot.y))
    height, width = cover.shape
    if not (0 <= ix < width and 0 <= iy < height) or cover[iy, ix] == 0:
        return None
    return hotspot


def _magenta_mask(frame: NDArray[np.uint8], cfg: dict[str, Any]) -> NDArray[np.uint8]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array(cfg["cursor_hsv_lower"], dtype=np.uint8)
    upper = np.array(cfg["cursor_hsv_upper"], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _largest_blob(
    mask: NDArray[np.uint8],
    min_area: int,
) -> tuple[NDArray[np.uint8], CursorState] | None:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    best = 0
    best_area = min_area - 1
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area > best_area:
            best = index
            best_area = area
    if best == 0:
        return None
    component = np.zeros(mask.shape, dtype=np.uint8)
    component[labels == best] = 255
    centroid = CursorState(x=float(centroids[best, 0]), y=float(centroids[best, 1]))
    return component, centroid


def _paint_windows_cursor(
    painted: NDArray[np.uint8],
    origin: tuple[int, int],
) -> tuple[NDArray[np.uint8], CursorState | None]:
    import ctypes
    from ctypes import wintypes

    user32, gdi32 = _win32()
    info = _CURSORINFO()
    info.cbSize = ctypes.sizeof(_CURSORINFO)
    if not user32.GetCursorInfo(ctypes.byref(info)) or info.flags != 1:
        return painted, None

    height, width = painted.shape[:2]
    hx = int(info.ptScreenPos.x) - int(origin[0])
    hy = int(info.ptScreenPos.y) - int(origin[1])
    if hx < -256 or hy < -256 or hx >= width + 256 or hy >= height + 256:
        return painted, None

    icon = _ICONINFO()
    if not user32.GetIconInfo(info.hCursor, ctypes.byref(icon)):
        return painted, _inside(hx, hy, width, height)
    try:
        _draw_icon(
            painted,
            info.hCursor,
            hx - int(icon.xHotspot),
            hy - int(icon.yHotspot),
            user32,
            gdi32,
        )
    finally:
        if icon.hbmMask:
            gdi32.DeleteObject(icon.hbmMask)
        if icon.hbmColor:
            gdi32.DeleteObject(icon.hbmColor)
    return painted, _inside(hx, hy, width, height)


def _inside(x: int, y: int, width: int, height: int) -> CursorState | None:
    if 0 <= x < width and 0 <= y < height:
        return CursorState(x=float(x), y=float(y))
    return None


def _draw_icon(frame: NDArray[np.uint8], hicon: Any, x: int, y: int, user32: Any, gdi32: Any) -> None:
    import ctypes

    height, width = frame.shape[:2]
    header = _BITMAPINFOHEADER()
    header.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
    header.biWidth = width
    header.biHeight = -height  # top-down
    header.biPlanes = 1
    header.biBitCount = 32
    header.biCompression = 0  # BI_RGB

    hdc_screen = user32.GetDC(0)
    if not hdc_screen:
        return
    hdc = None
    hbmp = None
    previous = None
    try:
        hdc = gdi32.CreateCompatibleDC(hdc_screen)
        if not hdc:
            return
        bits = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(hdc, ctypes.byref(header), 0, ctypes.byref(bits), None, 0)
        if not hbmp or not bits.value:
            return
        previous = gdi32.SelectObject(hdc, hbmp)
        if not previous:
            return
        bgra = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA))
        ctypes.memmove(bits.value, bgra.ctypes.data, bgra.nbytes)
        user32.DrawIconEx(hdc, int(x), int(y), hicon, 0, 0, 0, None, 3)
        out = np.empty((height, width, 4), dtype=np.uint8)
        ctypes.memmove(out.ctypes.data, bits.value, out.nbytes)
        frame[:] = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)
    finally:
        if hdc and previous:
            gdi32.SelectObject(hdc, previous)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        if hdc:
            gdi32.DeleteDC(hdc)
        user32.ReleaseDC(0, hdc_screen)


def _win32() -> tuple[Any, Any]:
    """Bind user32/gdi32 once with handle-sized argtypes (64-bit safe)."""
    global _WIN32_READY
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    if _WIN32_READY:
        return user32, gdi32

    user32.GetCursorInfo.argtypes = [ctypes.POINTER(_CURSORINFO)]
    user32.GetCursorInfo.restype = wintypes.BOOL
    user32.GetIconInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ICONINFO)]
    user32.GetIconInfo.restype = wintypes.BOOL
    user32.DrawIconEx.argtypes = [
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
        wintypes.HBRUSH,
        wintypes.UINT,
    ]
    user32.DrawIconEx.restype = wintypes.BOOL
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int

    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC,
        ctypes.POINTER(_BITMAPINFOHEADER),
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE,
        wintypes.DWORD,
    ]
    gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL

    _WIN32_READY = True
    return user32, gdi32


def _cursor_structs() -> None:
    """Define the Win32 structs once, after ctypes is importable."""
    import ctypes
    from ctypes import wintypes

    class POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    class CURSORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("hCursor", wintypes.HANDLE),
            ("ptScreenPos", POINT),
        ]

    class ICONINFO(ctypes.Structure):
        _fields_ = [
            ("fIcon", wintypes.BOOL),
            ("xHotspot", wintypes.DWORD),
            ("yHotspot", wintypes.DWORD),
            ("hbmMask", wintypes.HBITMAP),
            ("hbmColor", wintypes.HBITMAP),
        ]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    globals()["_CURSORINFO"] = CURSORINFO
    globals()["_ICONINFO"] = ICONINFO
    globals()["_BITMAPINFOHEADER"] = BITMAPINFOHEADER


if sys.platform == "win32":
    _cursor_structs()
