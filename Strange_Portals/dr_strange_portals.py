"""
Dr. Strange Hand Portals — live camera magic effect.
OpenCV + MediaPipe hand tracking. One effect at a time.

Endgame-accurate look: counter-rotating rings, a live warped "other side"
inside every portal, golden sparks showering off the rim, embers drifting
in the void, a honeycomb shield like Strange's flood-wall, and a giant
gateway portal straight out of the final battle.

    Gesture                     Effect
    -------                     ------
    index + another finger      Hold ~0.5s (or draw a circle) -> portal
    (2+ fingers) = cast         teleport follows your palm
    fist                        Charge a magic ring; open hand -> shockwave
    1 finger                    Gold magic-thread trail
    BOTH hands close together   A single portal grows between the palms
                                (stays until separated by ~2 hand widths)
    BOTH hands casting          A portal on each hand + red binding ropes

Controls:
    q / ESC          Quit
    p                Force portal on first hand
    g                Toggle the giant Endgame gateway portal
    c                Clear effects
"""

import math
import os
import random
import time
from collections import deque

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe import Image as MpImage, ImageFormat
except ImportError:
    raise SystemExit(
        "mediapipe is not installed.\n"
        "Install dependencies with:\n"
        "    pip install opencv-python mediapipe numpy Pillow matplotlib"
    )

try:
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib.font_manager as fm
except ImportError:
    raise SystemExit(
        "Pillow and matplotlib are required for the rune band.\n"
        "    pip install Pillow matplotlib"
    )

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/latest/"
             "hand_landmarker.task")


def _ensure_model():
    """Download the MediaPipe hand-landmarker model if it is missing."""
    if os.path.isfile(MODEL_PATH):
        return
    try:
        import urllib.request
    except ImportError:
        raise SystemExit("urllib is required to download the model.")
    print("Downloading hand_landmarker.task ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as exc:
        raise SystemExit(
            f"Could not download the hand-landmarker model.\n{exc}\n"
            "Download it manually to:\n    " + MODEL_PATH
        )
    print("Model downloaded.")


TAU = 2 * math.pi

# BGR palette — MCU-style orange / gold
VOID_BGR    = (8, 8, 18)
GOLD_BGR    = (0, 215, 255)
STAR_BGR    = (0, 235, 255)
RING_BGR    = (0, 140, 255)
RING2_BGR   = (0, 165, 255)
RUNE_BGR    = (20, 180, 255)
HOT_BGR     = (180, 255, 255)
EMBER_BGR   = (15, 130, 255)
HEX_BGR     = (20, 120, 170)
LINK_BGR    = (0, 90, 255)
VIOLET_BGR  = (220, 80, 200)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def midpoint(a, b):
    return ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)


def apply_glow(frame, overlay, sigma=5, boost=1.2):
    if overlay is None:
        return
    glow = cv2.GaussianBlur(overlay, (0, 0), sigma)
    frame[:] = cv2.addWeighted(frame, 1.0, glow, boost, 0)
    frame[:] = cv2.addWeighted(frame, 1.0, overlay, 0.95, 0)


# ----------------------------------------------------------------------------
# Particle field — golden sparks off the rim + embers drifting inside
# ----------------------------------------------------------------------------

class SparkField:
    """Small glowing particles with velocity + gravity, used for the shower
    of sparks that flies off a portal rim, and for embers inside the void."""

    def __init__(self, maxlen=140):
        self.parts = deque(maxlen=maxlen)

    def _add(self, x, y, vx, vy, life, size, color):
        self.parts.append([float(x), float(y), float(vx), float(vy),
                           float(life), 0.0, float(size), color])

    def emit_rim(self, cx, cy, r, n):
        """Sparks launched outward from random rim angles (tangential kick)."""
        if r <= 2:
            return
        for _ in range(n):
            a = random.uniform(0, TAU)
            sp = random.uniform(0.5, 2.2) * max(24, r * 0.9)
            ang = a + random.uniform(-0.75, 0.75)
            hot = random.random() < 0.35
            self._add(
                cx + math.cos(a) * r, cy + math.sin(a) * r,
                math.cos(ang) * sp, math.sin(ang) * sp - random.uniform(0, 40),
                random.uniform(0.35, 1.0), random.uniform(1.0, 3.0),
                HOT_BGR if hot else GOLD_BGR,
            )

    def emit_arc(self, cx, cy, r, ang_end, n):
        """Sparks fired near the bright head of a drawn cast-arc."""
        if r <= 2:
            return
        for _ in range(n):
            a = ang_end + random.uniform(-0.25, 0.25)
            sp = random.uniform(1.0, 2.6) * max(24, r * 0.9)
            self._add(
                cx + math.cos(a) * r, cy + math.sin(a) * r,
                math.cos(a) * sp, math.sin(a) * sp - random.uniform(0, 60),
                random.uniform(0.3, 0.8), random.uniform(1.0, 2.6), GOLD_BGR,
            )

    def emit_inside(self, cx, cy, r, n):
        """Slow embers drifting upward inside the portal void."""
        if r <= 2:
            return
        for _ in range(n):
            a = random.uniform(0, TAU)
            rr = random.uniform(0, r * 0.92)
            hot = random.random() < 0.25
            self._add(
                cx + math.cos(a) * rr, cy + math.sin(a) * rr,
                random.uniform(-10, 10), random.uniform(-42, -8),
                random.uniform(0.5, 1.4), random.uniform(0.8, 2.0),
                HOT_BGR if hot else EMBER_BGR,
            )

    def update(self, dt):
        for p in self.parts:
            p[5] += dt
            p[3] += 260 * dt                     # gravity
            p[2] *= 0.985
            p[3] *= 0.985
            p[0] += p[2] * dt
            p[1] += p[3] * dt

    def draw(self, overlay, cx=None, cy=None, r=None):
        """Draw particles fading out. If a radius is given, clip to the disk."""
        for p in self.parts:
            life, age = p[4], p[5]
            if age >= life:
                continue
            f = max(0.0, 1.0 - age / life)
            x, y = int(p[0]), int(p[1])
            if cx is not None and math.hypot(x - cx, y - cy) > r:
                continue
            col = p[7]
            cv2.circle(overlay, (x, y), max(1, int(p[6] * f)),
                       (int(col[0] * f), int(col[1] * f), int(col[2] * f)),
                       -1, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Portal interior — a warped, mirrored, fire-lit version of the room you're
# in, seen through the ring (the "other side").
# ----------------------------------------------------------------------------

def portal_interior(frame, overlay, cx, cy, r, t):
    """Fill the portal disk with a slowly rotating, mirror-flipped, warm
    view of the live camera feed so the portal looks like a window into a
    burning battlefield instead of an empty black hole."""
    if frame is None or r < 8:
        return
    h, w = frame.shape[:2]
    zoom = 1.0 + 0.12 * math.sin(t * 0.6)
    rot = math.sin(t * 0.3) * 10.0
    M = cv2.getRotationMatrix2D((cx, cy), rot, zoom)
    warp = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)
    warp = cv2.flip(warp, 1)                       # the mirror side
    warm = warp.astype(np.int32)
    warm[:, :, 0] = warm[:, :, 0] * 0.45           # kill blue -> fire orange
    warm[:, :, 1] = warm[:, :, 1] * 1.0
    warm[:, :, 2] = warm[:, :, 2] * 1.5            # boost red
    warm = np.clip(warm * 0.75 + 16, 0, 255).astype(np.uint8)
    disk = np.zeros((h, w), np.uint8)
    cv2.circle(disk, (cx, cy), max(2, int(r * 0.97)), 255, -1, cv2.LINE_AA)
    disk = cv2.GaussianBlur(disk, (0, 0), 3)       # feather the rim
    disk3 = disk[..., None].astype(np.float32) / 255.0
    overlay[:] = (warm * disk3 + overlay * (1.0 - disk3)).astype(np.uint8)


# ----------------------------------------------------------------------------
# Rune band — angular glyphs placed at evenly-spaced angles around the rim
# ----------------------------------------------------------------------------

class _RuneBand:
    """One runic glyph placed at every angle slot around the rim.

    We render a single glyph in PIL using an angular italic font, then
    rotate the raster per slot so each glyph faces outward. Rotating the
    whole ring each frame gives a continuous orbit effect.
    """

    # 24 unique symbols, recycled around the ring for variety
    GLYPHS = (
        "ᚠᚢᚦᚨᚱᚲᚷᚹ ᚺᚾᛁᛂᛇᛉᛋ"
        "ᛏᛒᛖᛗᛚᛜᛞᛟ ✶✦✧✩"
    )

    def __init__(self):
        # Find an angular, italic-looking system font.
        font_path = None
        for family, style in (("serif", "italic"),
                              ("DejaVu Serif", "italic"),
                              ("Liberation Serif", "italic")):
            try:
                font_path = fm.findfont(
                    fm.FontProperties(family=family, style=style),
                    fallback_to_default=False,
                )
                if font_path and os.path.isfile(font_path):
                    break
            except Exception:
                continue
        if not font_path or not os.path.isfile(font_path):
            font_path = fm.findfont(
                fm.FontProperties(family="serif"), fallback_to_default=True
            )

        self._font_path = font_path
        self._cache = {}

    def _glyph_mask(self, glyph, size_px):
        """Render a single glyph as a binary mask (uint8, 0 or 255)."""
        key = (glyph, size_px)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        font = ImageFont.truetype(self._font_path, size_px)
        # Measure
        bbox = font.getbbox(glyph)
        gw = bbox[2] - bbox[0] + 4
        gh = bbox[3] - bbox[1] + 4
        img = Image.new("L", (gw, gh), 0)
        d = ImageDraw.Draw(img)
        d.text((-bbox[0] + 2, -bbox[1] + 2), glyph, font=font, fill=255)
        mask = np.array(img)
        self._cache[key] = mask
        return mask

    def draw(self, overlay, cx, cy, r_inner, r_outer, t):
        """Place one glyph per angle slot around the rim."""
        if overlay is None or r_outer <= 8:
            return
        cx, cy = int(cx), int(cy)
        r = (r_inner + r_outer) * 0.5
        # Glyph height fills the band; the mask can be taller than the
        # band itself because the rotated glyph extends radially.
        band_h = max(10, r_outer - r_inner)
        glyph_px = max(18, int(band_h * 1.7))

        n = 24
        for i in range(n):
            ang = t * 0.6 + i * TAU / n
            x = cx + math.cos(ang) * r
            y = cy + math.sin(ang) * r
            glyph = self.GLYPHS[i % len(self.GLYPHS)]
            mask = self._glyph_mask(glyph, glyph_px)
            # Rotate so the glyph faces outward (its baseline tangent to the ring)
            rot_deg = -math.degrees(ang) - 90
            M = cv2.getRotationMatrix2D((mask.shape[1] / 2, mask.shape[0] / 2),
                                        rot_deg, 1.0)
            rot_mask = cv2.warpAffine(
                mask, M, (mask.shape[1], mask.shape[0]),
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            h, w = rot_mask.shape
            x0 = int(x) - w // 2
            y0 = int(y) - h // 2
            # Clip to overlay
            xs0, ys0 = max(0, x0), max(0, y0)
            xs1, ys1 = min(overlay.shape[1], x0 + w), min(overlay.shape[0], y0 + h)
            if xs1 <= xs0 or ys1 <= ys0:
                continue
            sub = rot_mask[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]
            # Paint bright gold where the mask is opaque
            overlay[ys0:ys1, xs0:xs1, 0] = np.where(
                sub > 0, GOLD_BGR[0], overlay[ys0:ys1, xs0:xs1, 0])
            overlay[ys0:ys1, xs0:xs1, 1] = np.where(
                sub > 0, GOLD_BGR[1], overlay[ys0:ys1, xs0:xs1, 1])
            overlay[ys0:ys1, xs0:xs1, 2] = np.where(
                sub > 0, GOLD_BGR[2], overlay[ys0:ys1, xs0:xs1, 2])


# Module-level singleton; created once
_RUNE_BAND = None


def _rune_band():
    global _RUNE_BAND
    if _RUNE_BAND is None:
        _RUNE_BAND = _RuneBand()
    return _RUNE_BAND


# ----------------------------------------------------------------------------
# MagicCircle — the shared look for every effect
# ----------------------------------------------------------------------------

# Layer flags
M_VOID     = 1 << 0   # dark filled centre
M_STAR     = 1 << 1   # 8-pointed star at the centre
M_RUNE     = 1 << 2   # angular runes orbiting the rim
M_TICKS    = 1 << 3   # short radial tick marks on the outer ring
M_FILL     = 1 << 4   # filled ring (vs. just an outline)
M_DUAL     = 1 << 5   # two outline rings (shockwave)
M_PULSE    = 1 << 6   # one-shot spawn pulse (portal cast)
M_ARC      = 1 << 7   # partial arc growing in (cast preview)
M_TICKS2   = 1 << 8   # inner gear ring, counter-rotates vs the outer ticks
M_HEX      = 1 << 9   # honeycomb shield fill (Strange's flood-wall)


def _draw_8point_star(overlay, cx, cy, r, color, thickness=2):
    """Two squares rotated 45° apart, joined as an 8-pointed star."""
    # Square 1
    s1 = r * 0.78
    sq1 = np.array([
        (cx + s1, cy),
        (cx, cy + s1),
        (cx - s1, cy),
        (cx, cy - s1),
    ], dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(overlay, [sq1], True, color, thickness, cv2.LINE_AA)
    # Square 2 (rotated 45°)
    s2 = r * 0.78
    pts2 = []
    for i in range(4):
        a = math.pi / 4 + i * math.pi / 2
        pts2.append((cx + s2 * math.cos(a), cy + s2 * math.sin(a)))
    sq2 = np.array(pts2, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(overlay, [sq2], True, color, thickness, cv2.LINE_AA)
    # Cross-arms connecting tips
    arm = r * 0.95
    cv2.line(overlay, (int(cx - arm), cy), (int(cx + arm), cy),
             color, 1, cv2.LINE_AA)
    cv2.line(overlay, (cx, int(cy - arm)), (cx, int(cy + arm)),
             color, 1, cv2.LINE_AA)


def _draw_ring(overlay, cx, cy, r, color, thickness=2):
    cv2.circle(overlay, (cx, cy), int(r), color, thickness, cv2.LINE_AA)


def _draw_arc(overlay, cx, cy, r, color, thickness, start_deg, end_deg):
    cv2.ellipse(
        overlay, (cx, cy), (int(r), int(r)), 0,
        start_deg, end_deg, color, thickness, cv2.LINE_AA,
    )


def _draw_hex_fill(overlay, cx, cy, r, t, color, thickness=1):
    """Honeycomb lattice filling the disk — Strange's Endgame shield wall."""
    if r < 30:
        return
    s = max(10, r / 5.5)              # hex "radius"
    w_ = math.sqrt(3) * s             # flat-to-flat width
    steps = int(r / (w_ * 0.5)) + 3
    for row in range(-steps, steps + 1):
        for col in range(-steps, steps + 1):
            x = cx + col * w_ * 0.75
            y = cy + row * s * 1.5 + (0 if col % 2 == 0 else s * 0.75)
            if math.hypot(x - cx, y - cy) > r - s * 0.4:
                continue
            pts = []
            for i in range(6):
                a = math.pi / 6 + i * math.pi / 3 + t * 0.02
                pts.append((x + math.cos(a) * s, y + math.sin(a) * s))
            pts32 = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(overlay, [pts32], True, color, thickness, cv2.LINE_AA)


def draw_magic_circle(overlay, cx, cy, radius, t, flags=M_VOID | M_STAR | M_RUNE | M_TICKS | M_FILL,
                      flicker=1.0, arc_progress=1.0, pulse_r=0.0, pulse_alpha=0.0,
                      interior_frame=None):
    """Render the shared MCU-style ring/star/rune look at (cx, cy, radius).

    flicker         — global brightness multiplier (0..1.5)
    arc_progress    — 0..1, used by M_ARC to draw a partial ring
    pulse_r         — extra radius for a one-shot spawn pulse
    pulse_alpha     — brightness of the spawn pulse (0..1)
    interior_frame  — live camera frame used as the portal's "other side"
    """
    if radius < 4:
        return
    cx, cy = int(cx), int(cy)
    r = int(radius)

    fl = max(0.0, flicker)
    def c(bgr):
        return tuple(max(0, min(255, int(ch * fl))) for ch in bgr)

    # ---- void / "other side" interior ----
    if flags & M_VOID:
        if interior_frame is not None:
            portal_interior(interior_frame, overlay, cx, cy, r, t)
        else:
            cv2.circle(overlay, (cx, cy), r - 4, VOID_BGR, -1, cv2.LINE_AA)

    # ---- honeycomb shield fill ----
    if flags & M_HEX:
        _draw_hex_fill(overlay, cx, cy, r - 6, t, c(HEX_BGR))

    # ---- thick filled ring (outer band) ----
    if flags & M_FILL:
        # The annulus is built by drawing the filled disk then punching a
        # smaller void on top. We make the band about 14% of the radius
        # so the orange is clearly visible against the void.
        band = max(6, int(r * 0.14))
        cv2.circle(overlay, (cx, cy), r, c(RING_BGR), -1, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), r - band, VOID_BGR, -1, cv2.LINE_AA)
        # Bright inner edge of the annulus
        cv2.circle(overlay, (cx, cy), r - band, c(RING2_BGR), 1, cv2.LINE_AA)
        # Bright outer edge of the annulus
        cv2.circle(overlay, (cx, cy), r, c(GOLD_BGR), 1, cv2.LINE_AA)
        r_inner = r - band - 2  # inner reference ring sits just inside the band
    else:
        r_inner = r - 6
    # ---- inner thin gold reference ring ----
    _draw_ring(overlay, cx, cy, r_inner, c(GOLD_BGR), 1)

    # ---- outer tick marks (counter-rotate against the runes) ----
    if flags & M_TICKS and r > 30:
        for i in range(8):
            a = -t * 0.5 + i * TAU / 8
            r1 = r - 6
            r2 = r + (4 if i % 2 == 0 else 0)
            x1, y1 = cx + math.cos(a) * r1, cy + math.sin(a) * r1
            x2, y2 = cx + math.cos(a) * r2, cy + math.sin(a) * r2
            cv2.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)),
                     c(GOLD_BGR), 1, cv2.LINE_AA)

    # ---- inner gear ring (same direction as the runes) ----
    if flags & M_TICKS2 and r > 26:
        rr = r_inner - 2
        for i in range(16):
            a = t * 0.7 + i * TAU / 16
            r1 = rr - 3
            r2 = rr + (3 if i % 2 == 0 else 0)
            x1, y1 = cx + math.cos(a) * r1, cy + math.sin(a) * r1
            x2, y2 = cx + math.cos(a) * r2, cy + math.sin(a) * r2
            cv2.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)),
                     c(RING2_BGR), 1, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), rr, c(RING_BGR), 1, cv2.LINE_AA)

    # ---- runes ----
    if flags & M_RUNE and r > 50:
        rb = _rune_band()
        rb.draw(overlay, cx, cy, r - 16, r, t)

    # ---- centre star ----
    if flags & M_STAR and r > 18:
        star_r = max(6, int(r * 0.32))
        _draw_8point_star(overlay, cx, cy, star_r, c(STAR_BGR), thickness=2)
        # bright core
        cv2.circle(overlay, (cx, cy), max(2, star_r // 6),
                   c(STAR_BGR), -1, cv2.LINE_AA)

    # ---- spawn pulse (one-shot expanding ring) ----
    if flags & M_PULSE and pulse_alpha > 0:
        pr = int(r * (1.0 + pulse_r))
        pa = max(0, min(255, int(pulse_alpha * 255)))
        col = (GOLD_BGR[0], GOLD_BGR[1], GOLD_BGR[2])
        # translucent ring
        overlay_pulse = np.zeros_like(overlay)
        cv2.circle(overlay_pulse, (cx, cy), pr, col, 2, cv2.LINE_AA)
        mask = overlay_pulse.sum(axis=2) > 0
        overlay[mask] = (
            pa * overlay_pulse[mask] + (255 - pa) * overlay[mask]
        ) // 255

    # ---- growing arc (cast preview) ----
    if flags & M_ARC and arc_progress < 1.0:
        end = max(0.5, arc_progress * 360.0)
        cv2.ellipse(overlay, (cx, cy), (r, r), 0,
                    0, end, c(GOLD_BGR), 3, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), 3, c(STAR_BGR), -1, cv2.LINE_AA)
    elif flags & M_ARC:
        # fully filled-in preview
        cv2.circle(overlay, (cx, cy), 3, c(STAR_BGR), -1, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Hand tracking
# ----------------------------------------------------------------------------

class TrackedHand:
    FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]

    def __init__(self, hand_id, norm_landmarks, frame_size):
        self.id = hand_id
        self.hl = norm_landmarks
        self.h, self.w = frame_size
        self.fingers = self._fingers()
        self.center = self._center()
        self.radius = self._radius()
        self.tip_index = self._px(8)
        self.gesture = self._classify()

    def _px(self, i):
        p = self.hl[i]
        return (int(p.x * self.w), int(p.y * self.h))

    def _fingers(self):
        wrist = np.array(self._px(0))
        hand = float(np.linalg.norm(np.array(self._px(9)) - wrist)) + 1e-6
        thumb = dist(self._px(4), self._px(17)) > hand * 0.5
        up = [thumb]
        for tip, pip in self.FINGERS:
            dt_ = np.linalg.norm(np.array(self._px(tip)) - wrist)
            dp = np.linalg.norm(np.array(self._px(pip)) - wrist)
            up.append(dt_ > dp * 1.08)
        return up

    def _center(self):
        pts = [self._px(0), self._px(5), self._px(9), self._px(13), self._px(17)]
        return (sum(p[0] for p in pts) // 5, sum(p[1] for p in pts) // 5)

    def _radius(self):
        a = np.array(self._px(0))
        b = np.array(self._px(9))
        return int(np.linalg.norm(b - a) * 1.1)

    def _classify(self):
        f = self.fingers
        # Only the 4 main fingers decide point vs cast — the thumb is usually
        # extended when pointing and must not count as a "second finger".
        n4 = sum(f[1:])
        if n4 >= 4:
            return "shield"
        if f[1] and n4 >= 2:
            return "cast"
        if f[1]:
            return "point"
        if n4 == 0:
            return "fist"
        return "idle"


class HandTracker:
    def __init__(self, model_path=MODEL_PATH, max_hands=2):
        self.options = mp_vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(
            self.options
        )
        self.ts = 0
        self.frame_size = (480, 640)
        self.hands = []
        self.next_id = 0
        self.prev_centers = {}

    def update(self, frame):
        # Use wall-clock ms so MediaPipe's VIDEO mode stays happy regardless
        # of the actual frame rate.
        self.ts = int(time.time() * 1000)
        h, w = frame.shape[:2]
        self.frame_size = (h, w)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = MpImage(image_format=ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(mp_image, self.ts)

        candidates = [TrackedHand(i, lm, (h, w))
                      for i, lm in enumerate(result.hand_landmarks or [])]

        new_map = {}
        used = set()
        for th in candidates:
            best_id, best_d = None, 1e9
            for pid, pc in self.prev_centers.items():
                if pid in used:
                    continue
                d = dist(pc, th.center)
                if d < best_d:
                    best_d, best_id = d, pid
            if best_id is not None and best_d < 140:
                th.id = best_id
                used.add(best_id)
            else:
                th.id = self.next_id
                self.next_id += 1
            new_map[th.id] = th.center
        self.prev_centers = new_map
        self.hands = candidates


# ----------------------------------------------------------------------------
# Portal — concentric rings + star + rune band, with a one-shot spawn pulse
# ----------------------------------------------------------------------------

class Portal:
    def __init__(self, center, radius):
        self.center = list(center)
        self.radius = 12.0            # grows in for a smooth cast
        self.target_center = list(center)
        self.target_radius = float(radius)
        self.t = 0.0
        self.growth = 0.0             # 0..1 entrance scale
        self.spawn_t = 0.0            # time since spawn, drives the pulse
        self.sparks = SparkField(150)  # shower off the rim
        self.embers = SparkField(60)   # embers drifting in the void

    def update(self, center, radius, dt, tstep):
        self.t += tstep
        k = 1.0 - math.exp(-dt * 10)
        self.center[0] += (center[0] - self.center[0]) * k
        self.center[1] += (center[1] - self.center[1]) * k
        self.target_radius = radius
        self.radius += (self.target_radius - self.radius) * (1 - math.exp(-dt * 6))
        self.growth = min(1.0, self.growth + dt * 2.5)
        self.spawn_t += tstep
        self.sparks.update(dt)
        self.embers.update(dt)
        cx, cy = int(self.center[0]), int(self.center[1])
        rr = int(self.radius * (0.4 + 0.6 * self.growth))
        if self.spawn_t < 0.6:
            self.sparks.emit_rim(cx, cy, rr, 7)
            self.embers.emit_inside(cx, cy, rr, 3)
        else:
            self.sparks.emit_rim(cx, cy, rr, 2)
            self.embers.emit_inside(cx, cy, rr, 1)

    def draw(self, overlay, frame):
        cx, cy = int(self.center[0]), int(self.center[1])
        r = int(self.radius * (0.4 + 0.6 * self.growth))
        if r < 4:
            return
        fl = 0.92 + 0.08 * math.sin(self.t * 7)
        # Spawn pulse: 0..0.5s, expands from r*1.0 to r*1.3, fading out
        if self.spawn_t < 0.5:
            p = self.spawn_t / 0.5
            pulse_r = p * 0.3
            pulse_alpha = 1.0 - p
        else:
            pulse_r, pulse_alpha = 0.0, 0.0
        draw_magic_circle(
            overlay, cx, cy, r, self.t,
            flags=M_VOID | M_STAR | M_RUNE | M_TICKS | M_TICKS2 | M_FILL | M_PULSE,
            flicker=fl, pulse_r=pulse_r, pulse_alpha=pulse_alpha,
            interior_frame=frame,
        )
        self.sparks.draw(overlay)
        self.embers.draw(overlay, cx, cy, r)


# ----------------------------------------------------------------------------
# Ring shield — the same circle, minus the runes and star
# ----------------------------------------------------------------------------

class PowerShield:
    """The honeycomb ring shield — like Strange's flood-wall in Endgame."""

    def __init__(self, center, radius):
        self.center = list(center)
        self.radius = 0.0
        self.target_radius = float(radius)
        self.t = 0.0
        self.growth = 0.0

    def update(self, center, radius, dt, tstep):
        self.t += tstep
        k = 1.0 - math.exp(-dt * 10)
        self.center[0] += (center[0] - self.center[0]) * k
        self.center[1] += (center[1] - self.center[1]) * k
        self.target_radius = radius
        self.radius += (self.target_radius - self.radius) * (1 - math.exp(-dt * 5))
        self.growth = min(1.0, self.growth + dt * 2.0)

    def draw(self, overlay):
        cx, cy = int(self.center[0]), int(self.center[1])
        r = int(self.radius * (0.4 + 0.6 * self.growth))
        if r < 4:
            return
        fl = 0.85 + 0.15 * math.sin(self.t * 4)
        # No runes, no star — honeycomb cells + rings + ticks
        draw_magic_circle(
            overlay, cx, cy, r, self.t,
            flags=M_VOID | M_TICKS | M_TICKS2 | M_FILL | M_HEX,
            flicker=fl,
        )


# ----------------------------------------------------------------------------
# Simple effects: thread, ball, shockwave, link, twin-orb
# ----------------------------------------------------------------------------

class EnergyTrail:
    def __init__(self, tip):
        self.pts = deque(maxlen=48)
        self.pts.append((float(tip[0]), float(tip[1])))
        self.t = 0.0

    def update(self, tip, tstep):
        self.t += tstep
        if dist(self.pts[-1], tip) > 3:
            self.pts.append((float(tip[0]), float(tip[1])))

    def draw(self, overlay):
        n = len(self.pts)
        # Build a soft alpha gradient via per-segment blend
        for i in range(1, n):
            f = i / max(n - 1, 1)
            col = (int(20 * f), int(180 * f), int(240 * f))
            cv2.line(overlay, (int(self.pts[i - 1][0]), int(self.pts[i - 1][1])),
                     (int(self.pts[i][0]), int(self.pts[i][1])),
                     col, 2, cv2.LINE_AA)
        # Bright tip
        cv2.circle(overlay, (int(self.pts[-1][0]), int(self.pts[-1][1])),
                   4, STAR_BGR, -1, cv2.LINE_AA)


class EnergyBall:
    """Charging ring that grows toward a full portal. Renders as a small
    MagicCircle with no runes (keeps it readable at small sizes)."""
    def __init__(self, center, radius):
        self.center = list(center)
        self.radius = 4.0
        self.t = 0.0

    def update(self, center, radius, dt, tstep):
        self.t += tstep
        k = 1.0 - math.exp(-dt * 8)
        self.center[0] += (center[0] - self.center[0]) * k
        self.center[1] += (center[1] - self.center[1]) * k
        self.radius += ((radius * 1.4 + 16) - self.radius) * k

    def draw(self, overlay):
        cx, cy = int(self.center[0]), int(self.center[1])
        r = int(self.radius)
        if r < 4:
            return
        fl = 0.9 + 0.1 * math.sin(self.t * 11)
        draw_magic_circle(
            overlay, cx, cy, r, self.t,
            flags=M_VOID | M_STAR | M_FILL,
            flicker=fl,
        )


class Shockwave:
    """Two concentric expanding rings, fading as they grow."""
    def __init__(self, center, target=320):
        self.center = list(center)
        self.r = 0.0
        self.target = float(target)
        self.speed = 900.0
        self.t = 0.0

    @property
    def alive(self):
        return self.r < self.target

    def update(self, dt):
        self.r += self.speed * min(dt, 0.1)
        self.t += dt

    def draw(self, overlay):
        bright = max(0.0, 1.0 - self.r / self.target)
        if bright <= 0:
            return
        cx, cy = int(self.center[0]), int(self.center[1])
        # Two rings at slightly different speeds
        r1 = int(self.r)
        r2 = int(self.r * 1.35 - 18)
        if r1 > 4:
            _draw_ring(overlay, cx, cy, r1,
                       tuple(int(c * bright) for c in GOLD_BGR),
                       thickness=2)
        if r2 > 4 and r2 > r1:
            _draw_ring(overlay, cx, cy, r2,
                       tuple(int(c * bright * 0.85) for c in GOLD_BGR),
                       thickness=2)


class HandLink:
    """Wobbly red binding ropes between two portals — like Strange roping
    Thanos — with a pulsing golden midpoint."""

    def __init__(self, p1, p2):
        self.p1 = list(p1)
        self.p2 = list(p2)
        self.t = 0.0

    def update(self, p1, p2, tstep):
        self.p1 = list(p1)
        self.p2 = list(p2)
        self.t += tstep

    def draw(self, overlay):
        x1, y1 = self.p1
        x2, y2 = self.p2
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy) or 1.0
        ux, uy = dx / L, dy / L
        px, py = -uy, ux
        for k in range(7):
            pts = []
            for i in range(9):
                f = i / 8.0
                wob = (math.sin(self.t * 6 - k * 1.3 + f * 3.5) * 14
                       * math.sin(math.pi * f))
                pts.append((x1 + ux * L * f + px * wob,
                            y1 + uy * L * f + py * wob))
            pts32 = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(overlay, [pts32], False, LINK_BGR, 2, cv2.LINE_AA)
        # Pulsing midpoint ring
        mid = midpoint(self.p1, self.p2)
        pulse = 0.6 + 0.4 * math.sin(self.t * 8)
        draw_magic_circle(
            overlay, mid[0], mid[1], 18, self.t,
            flags=M_VOID | M_STAR | M_FILL,
            flicker=pulse,
        )


class TwinOrb:
    """A single portal that lives between two hands when they come together."""
    def __init__(self, p1, p2):
        self.p1 = list(p1)
        self.p2 = list(p2)
        self.center = list(midpoint(p1, p2))
        self.t = 0.0
        self.growth = 0.0
        self.charge = 0.0
        self.sparks = SparkField(90)
        self.embers = SparkField(40)

    def update(self, p1, p2, tstep):
        self.p1 = list(p1)
        self.p2 = list(p2)
        self.center = list(midpoint(p1, p2))
        self.t += tstep
        d = dist(p1, p2)
        # Charge scales with how close the hands are; clamped 0..1
        self.charge = max(0.0, 1.0 - d / 220.0)
        self.charge = min(1.0, self.charge + 0.02)
        self.growth = min(1.0, self.growth + tstep * 2.0)
        cx, cy = int(self.center[0]), int(self.center[1])
        rr = int(40 + self.charge * 60) * int(0.4 + 0.6 * self.growth)
        self.sparks.update(tstep)
        self.embers.update(tstep)
        self.sparks.emit_rim(cx, cy, max(4, rr), 1)
        self.embers.emit_inside(cx, cy, max(4, rr), 1)

    def draw(self, overlay, frame=None):
        cx, cy = int(self.center[0]), int(self.center[1])
        r = int(40 + self.charge * 60) * int(0.4 + 0.6 * self.growth)
        if r < 4:
            return
        fl = 0.9 + 0.1 * math.sin(self.t * 6)
        draw_magic_circle(
            overlay, cx, cy, r, self.t,
            flags=M_VOID | M_STAR | M_RUNE | M_TICKS | M_TICKS2 | M_FILL,
            flicker=fl, interior_frame=frame,
        )
        self.sparks.draw(overlay)
        self.embers.draw(overlay, cx, cy, r)


# ----------------------------------------------------------------------------
# GiantPortal — the Endgame gateway, a huge portal that fills most of the
# screen and pours out a constant shower of golden sparks.
# ----------------------------------------------------------------------------

class GiantPortal:
    def __init__(self, center, radius):
        self.center = list(center)
        self.radius = 12.0
        self.target_radius = float(radius)
        self.t = 0.0
        self.growth = 0.0
        self.sparks = SparkField(220)
        self.embers = SparkField(90)

    def update(self, dt, tstep):
        self.t += tstep
        self.radius += (self.target_radius - self.radius) * (1 - math.exp(-dt * 4))
        self.growth = min(1.0, self.growth + dt * 1.6)
        cx, cy = int(self.center[0]), int(self.center[1])
        rr = int(self.radius * (0.3 + 0.7 * self.growth))
        self.sparks.update(dt)
        self.embers.update(dt)
        self.sparks.emit_rim(cx, cy, max(4, rr), 14 if self.growth < 1.0 else 4)
        self.embers.emit_inside(cx, cy, max(4, rr), 4)

    def draw(self, overlay, frame):
        cx, cy = int(self.center[0]), int(self.center[1])
        r = int(self.radius * (0.3 + 0.7 * self.growth))
        if r < 4:
            return
        fl = 0.9 + 0.1 * math.sin(self.t * 5)
        draw_magic_circle(
            overlay, cx, cy, r, self.t,
            flags=M_VOID | M_STAR | M_RUNE | M_TICKS | M_TICKS2 | M_FILL,
            flicker=fl, interior_frame=frame,
        )
        self.sparks.draw(overlay)
        self.embers.draw(overlay, cx, cy, r)


# ----------------------------------------------------------------------------
# Spell caster — one effect at a time, smooth + stable
# ----------------------------------------------------------------------------

class SpellCaster:
    PRIORITY = {"cast": 0, "fist": 2, "point": 3}

    def __init__(self):
        self.portals = {}
        self.shields = {}
        self.trails = {}
        self.balls = {}
        self.twin_orb = None
        self.link = None
        self.shockwaves = []
        self.history = {}
        self.hold = {}
        self.smooth = {}
        self.gstable = {}
        self.prev_gesture = {}
        self.last_seen = {}
        self.two_active = False
        self.forced_portal = False
        self.manual = None
        self.circles_now = 0.0
        self.mode = "none"
        self.sdt = 1.0 / 25
        self.giant = None
        self.frame_wh = (640, 480)
        self.preview_sparks = SparkField(80)

    def _smooth_center(self, hid, c, alpha=0.35):
        prev = self.smooth.get(hid)
        if prev is None:
            self.smooth[hid] = (float(c[0]), float(c[1]))
        else:
            self.smooth[hid] = (prev[0] + (c[0] - prev[0]) * alpha,
                                prev[1] + (c[1] - prev[1]) * alpha)
        return self.smooth[hid]

    def _stabilize(self, hid, g, require=3):
        cur, cnt = self.gstable.get(hid, (None, 0))
        if cur == g:
            self.gstable[hid] = (g, min(cnt + 1, 8))
            return g
        if cur is None:
            self.gstable[hid] = (g, 1)
            return g
        if cnt >= require:
            self.gstable[hid] = (g, 1)
            return g
        self.gstable[hid] = (cur, cnt + 1)
        return cur

    def _circles(self, hid, center, now):
        dq = self.history.setdefault(hid, deque(maxlen=100))
        dq.append((now, center[0], center[1]))
        pts = [(x, y) for t, x, y in dq if now - t <= 1.8]
        if len(pts) < 6:
            return 0.0
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        if max(math.hypot(p[0] - mx, p[1] - my) for p in pts) < 8:
            return 0.0
        angs = [math.atan2(p[1] - my, p[0] - mx) for p in pts]
        total = 0.0
        for i in range(1, len(angs)):
            d = angs[i] - angs[i - 1]
            if d > math.pi:
                d -= TAU
            if d < -math.pi:
                d += TAU
            total += d
        return abs(total) / TAU

    def _clear_hand(self, hid):
        for d in (self.portals, self.shields, self.trails, self.balls,
                  self.hold, self.smooth, self.gstable, self.history,
                  self.prev_gesture, self.last_seen):
            d.pop(hid, None)

    def update(self, hands, frame, overlay, dt, now):
        self.sdt = min(dt, 1.0 / 10)
        h, w = frame.shape[:2]
        self.frame_wh = (w, h)
        if self.giant is not None:
            self.giant.update(dt, self.sdt)
        ids = {h.id for h in hands}
        for h in hands:
            self.last_seen[h.id] = now

        # Walk once over last_seen (cheaper than 9 list() casts)
        for hid in list(self.last_seen):
            if hid not in ids and now - self.last_seen.get(hid, 0) > 0.4:
                self._clear_hand(hid)

        spells, centers, radii, tips, circles = {}, {}, {}, {}, {}
        self.circles_now = 0.0

        for i, hand in enumerate(hands):
            g = hand.gesture
            if self.forced_portal and i == 0:
                g = "cast"
            if i == 0 and self.manual:
                g = self.manual
            g = self._stabilize(hand.id, g)
            sc = self._smooth_center(hand.id, hand.center)
            sc = (int(sc[0]), int(sc[1]))
            spells[hand.id] = g
            centers[hand.id] = sc
            radii[hand.id] = hand.radius
            tips[hand.id] = hand.tip_index
            c = self._circles(hand.id, sc, now)
            circles[hand.id] = c
            self.circles_now = max(self.circles_now, c)

        # ---- decide the one active effect ----
        twin_pair = link_pair = None
        mode = "single"
        winner = []

        if len(hands) == 2:
            h0, h1 = hands[0], hands[1]
            s1, s2 = centers[h0.id], centers[h1.id]
            r_avg = max((radii[h0.id] + radii[h1.id]) / 2.0, 40)
            d = dist(s1, s2)
            if d < r_avg * 1.7:
                self.two_active = True
            elif self.two_active and d < r_avg * 3.0:
                pass
            else:
                if self.two_active:
                    self.shockwaves.append(Shockwave(midpoint(s1, s2),
                                                     target=360))
                self.two_active = False
            if self.two_active:
                mode = "twin"
                twin_pair = (s1, s2)
            elif spells.get(h0.id) == "cast" and spells.get(h1.id) == "cast":
                mode = "dual"
                winner = [("cast", h0.id), ("cast", h1.id)]
                link_pair = (s1, s2)
        else:
            self.two_active = False
            self.twin_orb = None
            self.link = None

        if mode == "single":
            cands = [(self.PRIORITY.get(g, 99), g, hid)
                     for hid, g in spells.items() if g in self.PRIORITY]
            for hid in self.portals:
                if hid not in spells and all(p != hid for _, _, p in cands):
                    cands.append((0, "cast", hid))
            if cands:
                cands.sort(key=lambda x: x[0])
                winner = [(cands[0][1], cands[0][2])]
        self.mode = mode if winner or twin_pair else "none"

        # ---- keep only the winning effect; drop the rest ----
        win_ids = {hid for _, hid in winner}
        for d in (self.shields, self.trails, self.hold):
            for hid in list(d):
                if hid not in win_ids:
                    d.pop(hid, None)
        for hid in list(self.portals):
            if hid not in win_ids:
                self.portals.pop(hid, None)

        # ---- update winners ----
        for kind, hid in winner:
            if kind == "cast":
                if hid not in centers:
                    p = self.portals.get(hid)
                    if p is not None:
                        p.update(p.center, p.radius, 0.02, self.sdt)
                    continue
                sc, r = centers[hid], radii[hid]
                portal_r = r * 2.0 + 50
                if hid not in self.hold:
                    self.hold[hid] = now
                held = now - self.hold[hid]
                if hid in self.portals or circles.get(hid, 0) >= 0.35 \
                        or held >= 0.5 or self.forced_portal:
                    if hid not in self.portals:
                        self.portals[hid] = Portal(sc, portal_r)
                    self.portals[hid].update(sc, portal_r, dt, self.sdt)
                else:
                    self._cast_preview(overlay, sc, held)
            elif kind == "point":
                if hid not in self.trails:
                    self.trails[hid] = EnergyTrail(tips[hid])
                self.trails[hid].update(tips[hid], self.sdt)
            elif kind == "fist":
                sc, r = centers[hid], radii[hid]
                if hid not in self.balls:
                    self.balls[hid] = EnergyBall(sc, 0)
                self.balls[hid].update(sc, r, dt, self.sdt)

        # fist release -> shockwave
        for hid in list(self.balls):
            if self.prev_gesture.get(hid) == "fist" and spells.get(hid) != "fist":
                ball = self.balls.pop(hid)
                if ball.radius > 10:
                    self.shockwaves.append(Shockwave(ball.center))

        if twin_pair is not None:
            if self.twin_orb is None:
                self.twin_orb = TwinOrb(*twin_pair)
            self.twin_orb.update(*twin_pair, self.sdt)
        if link_pair is not None:
            if self.link is None:
                self.link = HandLink(*link_pair)
            self.link.update(*link_pair, self.sdt)

        self.prev_gesture = dict(spells)

        # ---- draw ----
        if self.giant is not None:
            self.giant.draw(overlay, frame)
        for p in self.portals.values():
            p.draw(overlay, frame)
        for s in self.shields.values():
            s.draw(overlay)
        for tr in self.trails.values():
            tr.draw(overlay)
        for b in self.balls.values():
            b.draw(overlay)
        if self.twin_orb is not None:
            self.twin_orb.draw(overlay, frame)
        if self.link is not None:
            self.link.draw(overlay)
        self.shockwaves = [s for s in self.shockwaves if s.alive]
        for sw in self.shockwaves:
            sw.update(dt)
            sw.draw(overlay)

        return "+".join(sorted(set(spells.values()))) or "idle"

    def _cast_preview(self, overlay, center, held):
        """A trail of golden fire tracing the portal circle — like Strange
        drawing a portal in the air — with a bright head that sheds sparks."""
        cx, cy = center
        prog = min(1.0, held / 0.5)
        ang_end = prog * TAU
        n = 26
        for i in range(n):
            a0 = i / n * ang_end
            a1 = (i + 1) / n * ang_end
            f = i / max(n - 1, 1)
            warm = 1.0 - f * 0.65
            col = (int(HOT_BGR[0] * warm + GOLD_BGR[0] * (1 - warm)),
                   int(HOT_BGR[1] * warm + GOLD_BGR[1] * (1 - warm)),
                   int(HOT_BGR[2] * warm + GOLD_BGR[2] * (1 - warm)))
            thick = max(1, int(6 * (1.0 - f * 0.5)))
            cv2.ellipse(overlay, (cx, cy), (40, 40), 0,
                        math.degrees(a0), math.degrees(a1),
                        col, thick, cv2.LINE_AA)
        # bright head that traces the circle
        hx = cx + math.cos(ang_end) * 40
        hy = cy + math.sin(ang_end) * 40
        cv2.circle(overlay, (int(hx), int(hy)), 9, GOLD_BGR, 2, cv2.LINE_AA)
        cv2.circle(overlay, (int(hx), int(hy)), 5, STAR_BGR, -1, cv2.LINE_AA)
        self.preview_sparks.emit_arc(cx, cy, 40, ang_end, 2)
        self.preview_sparks.update(self.sdt)
        self.preview_sparks.draw(overlay)


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------

def draw_hud(frame, label, fps, circles, mode, dbg):
    hint = "1-4=force  2fingers=portal  fist=charge  1=thread  join=orb  g=gateway  q=quit"
    cv2.putText(frame, hint, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                (200, 200, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Gesture:{label}  Mode:{mode}  circle:{circles:.1f}  "
                f"FPS:{fps:.0f}", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 215, 255), 1, cv2.LINE_AA)
    if dbg:
        for i, line in enumerate(dbg.split("|")):
            cv2.putText(frame, line, (10, 70 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 150, 150), 1,
                        cv2.LINE_AA)


def main():
    import sys as _sys
    import traceback

    _ensure_model()

    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "portal_errors.log")
    with open(log_path, "a") as log:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise SystemExit("Could not open the camera (is it in use elsewhere?).")

        tracker = HandTracker()
        caster = SpellCaster()
        # MediaPipe exposes hand connections differently across versions.
        try:
            connections = mp.solutions.hands.HAND_CONNECTIONS
        except AttributeError:
            connections = mp_vision.HandLandmarksConnections.HAND_CONNECTIONS
        lm_spec = mp_vision.drawing_utils.DrawingSpec(
            color=(0, 200, 255), thickness=2, circle_radius=3)
        cn_spec = mp_vision.drawing_utils.DrawingSpec(
            color=(0, 90, 170), thickness=2, circle_radius=2)

        prev = cv2.getTickCount()
        fps = 0.0

        while True:
            try:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)

                now = cv2.getTickCount()
                dt = max((now - prev) / cv2.getTickFrequency(), 1e-5)
                prev = now

                tracker.update(frame)

                for hand in tracker.hands:
                    mp_vision.drawing_utils.draw_landmarks(
                        frame, hand.hl, connections,
                        landmark_drawing_spec=lm_spec,
                        connection_drawing_spec=cn_spec,
                    )

                dbg = "|".join(
                    f"{h.id}:{''.join('1' if f else '0' for f in h.fingers)}->{h.gesture}"
                    for h in tracker.hands
                )

                overlay = np.zeros_like(frame)
                label = caster.update(tracker.hands, frame, overlay, dt,
                                      time.time())
                apply_glow(frame, overlay)

                fps = 1.0 / max(dt, 1e-5)
                draw_hud(frame, label, fps, caster.circles_now, caster.mode, dbg)

                cv2.imshow("Dr. Strange Portals", frame)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc(file=log)
                log.flush()

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("p"):
                caster.forced_portal = not caster.forced_portal
            elif key == ord("c"):
                caster.portals.clear()
                caster.shields.clear()
                caster.trails.clear()
                caster.balls.clear()
                caster.shockwaves.clear()
                caster.twin_orb = None
                caster.link = None
                caster.giant = None
            elif key == ord("g"):
                if caster.giant is None:
                    w, h = caster.frame_wh
                    caster.giant = GiantPortal((w // 2, h // 2),
                                               min(w, h) * 0.55)
                else:
                    caster.giant = None
            elif key == ord("1"):
                caster.manual = "point"
            elif key == ord("2"):
                caster.manual = "cast"
            elif key == ord("3"):
                caster.manual = "shield"
            elif key == ord("4"):
                caster.manual = "fist"
            elif key == ord("0"):
                caster.manual = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
