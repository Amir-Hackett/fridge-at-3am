"""Bulb Beach: the inside of a fridge at 3 a.m.

The fridge bulb is the food's sun. A stick of butter sunbathes on a lettuce
lounger and has melted into a puddle; an egg tans on a napkin towel; a cherry
tomato floats on a lemon-slice ring in a jar-lid pool.

Pure standard library: a small signed-distance rasteriser with analytic
anti-aliasing, and a PNG writer built on zlib and struct. Deterministic.
"""
import math
import os
import struct
import zlib

W = H = 800          # output pixels
S = W / 1000.0       # design units (0..1000) -> pixels

BULB = (500.0, 170.0)


# ----------------------------------------------------------------- canvas
class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.r = [0.0] * (w * h)
        self.g = [0.0] * (w * h)
        self.b = [0.0] * (w * h)

    def fill(self, sdf, bbox, color, alpha=1.0, shade=None, soft=0.0):
        """Fill the region sdf<0 (design units). soft widens the edge (design units)."""
        x0, y0, x1, y1 = bbox
        px0 = max(0, int(x0 * S) - 2)
        py0 = max(0, int(y0 * S) - 2)
        px1 = min(self.w, int(x1 * S) + 3)
        py1 = min(self.h, int(y1 * S) + 3)
        R, G, B, w = self.r, self.g, self.b, self.w
        inv = 1.0 / S
        edge = 1.0 + soft * S
        cr, cg, cb = color
        for py in range(py0, py1):
            yd = (py + 0.5) * inv
            row = py * w
            for px in range(px0, px1):
                xd = (px + 0.5) * inv
                d = sdf(xd, yd) * S
                if d >= edge * 0.5:
                    continue
                cov = 0.5 - d / edge
                if cov > 1.0:
                    cov = 1.0
                a = alpha * cov
                if shade is not None:
                    cr, cg, cb = shade(xd, yd)
                i = row + px
                R[i] += (cr - R[i]) * a
                G[i] += (cg - G[i]) * a
                B[i] += (cb - B[i]) * a

    def png(self):
        w, h = self.w, self.h

        def q(v):
            v = int(v + 0.5)
            return 0 if v < 0 else (255 if v > 255 else v)

        raw = bytearray(w * h * 3)
        raw[0::3] = bytes(map(q, self.r))
        raw[1::3] = bytes(map(q, self.g))
        raw[2::3] = bytes(map(q, self.b))
        stride = w * 3
        rows = bytearray()
        for y in range(h):
            rows.append(0)
            rows += raw[y * stride:(y + 1) * stride]

        def chunk(tag, data):
            c = struct.pack(">I", len(data)) + tag + data
            return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
                + chunk(b"IEND", b""))


# ----------------------------------------------------------------- shapes
def circle(cx, cy, r):
    return (lambda x, y: math.hypot(x - cx, y - cy) - r), (cx - r, cy - r, cx + r, cy + r)


def ellipse(cx, cy, a, b, ang=0.0):
    c, s = math.cos(ang), math.sin(ang)
    m = min(a, b)

    def f(x, y):
        dx, dy = x - cx, y - cy
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        return (math.sqrt((lx / a) ** 2 + (ly / b) ** 2) - 1.0) * m
    e = max(a, b)
    return f, (cx - e, cy - e, cx + e, cy + e)


def rrect(x0, y0, x1, y1, rad, ang=0.0):
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2 - rad, (y1 - y0) / 2 - rad
    c, s = math.cos(ang), math.sin(ang)

    def f(x, y):
        dx, dy = x - cx, y - cy
        lx = abs(dx * c + dy * s) - hx
        ly = abs(-dx * s + dy * c) - hy
        ox, oy = max(lx, 0.0), max(ly, 0.0)
        return math.hypot(ox, oy) + min(max(lx, ly), 0.0) - rad
    e = math.hypot(x1 - x0, y1 - y0) / 2
    return f, (cx - e, cy - e, cx + e, cy + e)


def seg_dist(x, y, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    wx, wy = x - ax, y - ay
    L = vx * vx + vy * vy
    t = 0.0 if L == 0 else max(0.0, min(1.0, (wx * vx + wy * vy) / L))
    return math.hypot(wx - vx * t, wy - vy * t)


def polyline(pts, r):
    segs = list(zip(pts[:-1], pts[1:]))

    def f(x, y):
        return min(seg_dist(x, y, a[0], a[1], b[0], b[1]) for a, b in segs) - r
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return f, (min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r)


def capsule(ax, ay, bx, by, r):
    return polyline([(ax, ay), (bx, by)], r)


def polygon(pts):
    n = len(pts)

    def f(x, y):
        d = float("inf")
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = pts[i]
            xj, yj = pts[j]
            d = min(d, seg_dist(x, y, xi, yi, xj, yj))
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                inside = not inside
            j = i
        return -d if inside else d
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return f, (min(xs), min(ys), max(xs), max(ys))


def arc(cx, cy, r, a0, a1, w, n=14):
    pts = [(cx + r * math.cos(a0 + (a1 - a0) * i / n), cy + r * math.sin(a0 + (a1 - a0) * i / n))
           for i in range(n + 1)]
    return polyline(pts, w)


def ring(cx, cy, r, w):
    return (lambda x, y: abs(math.hypot(x - cx, y - cy) - r) - w), (cx - r - w, cy - r - w, cx + r + w, cy + r + w)


def hexc(h):
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def mix(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def vgrad(y0, y1, c0, c1):
    def f(x, y):
        t = (y - y0) / (y1 - y0)
        return mix(c0, c1, 0.0 if t < 0 else (1.0 if t > 1 else t))
    return f


# ----------------------------------------------------------------- helpers
def draw(cv, shape, color, alpha=1.0, shade=None, soft=0.0):
    f, bb = shape
    cv.fill(f, bb, hexc(color) if isinstance(color, str) else color, alpha, shade, soft)


def shadow(cv, cx, cy, a, b, alpha=0.55):
    """Soft contact shadow pushed away from the bulb."""
    dx = cx - BULB[0]
    off = max(-60.0, min(60.0, dx * 0.12))
    draw(cv, ellipse(cx + off, cy, a, b), (5, 8, 20), alpha, soft=b * 0.9)


def eye(cv, x, y, r, look=(0.25, 0.1)):
    draw(cv, circle(x, y, r), "ffffff")
    draw(cv, circle(x + look[0] * r, y + look[1] * r, r * 0.55), "15121a")
    draw(cv, circle(x + look[0] * r + r * 0.2, y + look[1] * r - r * 0.22, r * 0.18), "ffffff")


def shades(cv, x, y, lens, gap, ang=0.0):
    """Cartoon sunglasses centred at x,y."""
    c, s = math.cos(ang), math.sin(ang)
    lx, ly = -gap / 2 - lens, 0
    rx, ry = gap / 2 + lens, 0
    L = (x + lx * c - ly * s, y + lx * s + ly * c)
    Rr = (x + rx * c - ry * s, y + rx * s + ry * c)
    draw(cv, capsule(L[0], L[1], Rr[0], Rr[1], lens * 0.18), "0e0c12")
    for p in (L, Rr):
        draw(cv, rrect(p[0] - lens, p[1] - lens * 0.75, p[0] + lens, p[1] + lens * 0.75, lens * 0.5, ang), "0e0c12")
        draw(cv, capsule(p[0] - lens * 0.55, p[1] - lens * 0.25, p[0] - lens * 0.1, p[1] - lens * 0.45,
                         lens * 0.12), "6d7aa8")


# ----------------------------------------------------------------- scene
def scene(cv):
    # back wall and box interior in perspective
    draw(cv, rrect(-10, -10, 1010, 1010, 0), "0c1631", shade=vgrad(0, 1000, hexc("16274f"), hexc("0a1228")))
    draw(cv, polygon([(0, 0), (130, 95), (130, 620), (0, 720)]), "0e1a3a",
         shade=vgrad(0, 720, hexc("1b2d5a"), hexc("0d1733")))
    draw(cv, polygon([(1000, 0), (870, 95), (870, 620), (1000, 720)]), "0e1a3a",
         shade=vgrad(0, 720, hexc("1b2d5a"), hexc("0d1733")))
    draw(cv, polygon([(0, 0), (1000, 0), (870, 95), (130, 95)]), "1a2c58")

    # bulb housing and bulb
    draw(cv, rrect(430, 80, 570, 140, 16), "8c96ad")
    draw(cv, rrect(445, 125, 555, 150, 8), "6b7590")

    # glass shelf: surface, front edge
    draw(cv, polygon([(130, 620), (870, 620), (1000, 735), (0, 735)]), "1d3566",
         shade=vgrad(620, 735, hexc("223d73"), hexc("2c4c86")))
    draw(cv, rrect(-10, 728, 1010, 760, 6), "7fb4d8", shade=vgrad(728, 760, hexc("a9d6f0"), hexc("4d7fa8")))

    # crisper drawer below
    draw(cv, rrect(-10, 760, 1010, 1010, 0), "101c3c", shade=vgrad(760, 1000, hexc("152550"), hexc("070d1e")))
    draw(cv, rrect(40, 790, 960, 1040, 30), "2a3f6c", 0.55)
    draw(cv, capsule(330, 830, 670, 830, 12), "0a1226", 0.8)

    # digital temperature display on the left wall, reading 3:00
    clock(cv)

    # door rack on the right edge (seen from inside)
    door_rack(cv)

    # --- characters on the shelf
    egg_on_towel(cv)
    butter_on_lounger(cv)
    tomato_pool(cv)
    umbrella(cv, 330, 690)


def seven_seg(cv, x, y, w, h, digit, col):
    segs = {
        "a": (0, 0, 1, 0), "b": (1, 0, 1, .5), "c": (1, .5, 1, 1), "d": (0, 1, 1, 1),
        "e": (0, .5, 0, 1), "f": (0, 0, 0, .5), "g": (0, .5, 1, .5)}
    on = {"3": "abcdg", "0": "abcdef"}[digit]
    for k in on:
        a0, b0, a1, b1 = segs[k]
        draw(cv, capsule(x + a0 * w, y + b0 * h, x + a1 * w, y + b1 * h, w * 0.13), col)


def clock(cv):
    draw(cv, rrect(28, 250, 118, 300, 8), "05080f")
    col = hexc("5ff0ff")
    seven_seg(cv, 40, 262, 14, 26, "3", col)
    draw(cv, circle(66, 269, 2.4), col)
    draw(cv, circle(66, 282, 2.4), col)
    seven_seg(cv, 74, 262, 14, 26, "0", col)
    seven_seg(cv, 97, 262, 14, 26, "0", col)


def door_rack(cv):
    # door liner strip
    draw(cv, polygon([(905, -10), (1010, -10), (1010, 1010), (905, 1010)]), "17264c",
         shade=vgrad(0, 1000, hexc("1c2f5c"), hexc("0b1430")))
    # milk carton in the rack
    draw(cv, rrect(915, 330, 1010, 520, 6), "e9eef6")
    draw(cv, polygon([(915, 330), (962, 285), (1010, 330)]), "d4dbe8")
    draw(cv, rrect(915, 410, 1010, 455, 0), "3b78c4")
    # rack bar
    draw(cv, rrect(898, 470, 1010, 530, 10), "8fc3e6", 0.55)
    draw(cv, capsule(898, 470, 1010, 470, 5), "b9e0f7")


def egg_on_towel(cv):
    cx, base = 205, 700
    shadow(cv, cx, base + 6, 125, 18)
    # striped napkin towel (lies flat in perspective)
    towel = polygon([(95, 668), (300, 668), (322, 712), (78, 712)])
    draw(cv, towel, "f2f2f2")
    for i in range(6):
        t0 = i / 6
        if i % 2 == 0:
            x0 = 95 + t0 * 205
            x1 = 95 + (t0 + 1 / 6) * 205
            b0 = 78 + t0 * 244
            b1 = 78 + (t0 + 1 / 6) * 244
            draw(cv, polygon([(x0, 668), (x1, 668), (b1, 712), (b0, 712)]), "e0453c")
    # the egg lying back, head to the left, tilted up a little
    eg = ellipse(cx, 662, 92, 58, -0.12)
    draw(cv, eg, "f6ead6", shade=lambda x, y: mix(hexc("fff6e6"), hexc("d9c4a2"), max(0.0, min(1.0, (y - 610) / 110))))
    # face
    shades(cv, cx - 42, 642, 15, 6, -0.12)
    draw(cv, arc(cx - 40, 660, 15, 0.3, 2.8, 2.6), "5a3a2a")
    # little arm behind the head
    draw(cv, arc(cx - 85, 640, 22, -1.6, 0.6, 4), "d9c4a2")


def butter_on_lounger(cv):
    cx = 515
    shadow(cv, cx, 712, 170, 20)
    # lounger: lettuce leaf. Legs, then the leaf bed with a raised back on the left.
    for lx in (395, 640):
        draw(cv, capsule(lx, 660, lx, 708, 5), "9aa6b8")
    leaf = polygon([(355, 600), (390, 585), (430, 640), (660, 640), (690, 650), (665, 672), (420, 672), (360, 640)])
    draw(cv, leaf, "5fbf4a", shade=vgrad(585, 672, hexc("8be06a"), hexc("3f9a36")))
    for k in range(5):
        x = 440 + k * 45
        draw(cv, capsule(x, 645, x + 22, 668, 2.2), "a8ec8a", 0.7)
    draw(cv, capsule(370, 610, 660, 658, 3), "c6f5a8", 0.6)

    # melted puddle dripping off the lounger and onto the glass
    draw(cv, ellipse(560, 708, 110, 16), "f3c63a")
    draw(cv, ellipse(545, 704, 60, 7), "ffe58a", 0.8)
    for (x, y0, y1, r) in ((470, 668, 690, 7), (560, 668, 704, 9), (640, 668, 696, 6)):
        draw(cv, capsule(x, y0, x, y1, r), "f3c63a")

    # the butter: a slumped block, top sagging, lying back with its head on the raised end
    body = polygon([(385, 598), (420, 588), (470, 618), (610, 622), (650, 630), (655, 650),
                    (640, 660), (430, 662), (395, 640)])
    draw(cv, body, "ffd84a", shade=vgrad(588, 662, hexc("fff0a0"), hexc("f0b92e")))
    draw(cv, capsule(470, 624, 640, 632, 4), "fff6c4", 0.8)
    # melting blobs sliding off the far end
    draw(cv, circle(655, 648, 14), "ffd84a")
    draw(cv, ellipse(668, 664, 16, 9), "f6c83e")
    # face on the raised end
    shades(cv, 415, 610, 13, 5, 0.35)
    draw(cv, arc(424, 628, 12, 0.6, 2.6, 2.4), "7a4a12")
    # sweat drop
    draw(cv, circle(452, 600, 5), "fff6c4")


def tomato_pool(cv):
    cx, cy = 760, 690
    shadow(cv, cx, cy + 20, 120, 22)
    # jar lid pool
    draw(cv, ellipse(cx, cy + 6, 118, 34), "8f98a8")
    draw(cv, ellipse(cx, cy, 118, 34), "c9d0dc")
    draw(cv, ellipse(cx, cy + 2, 104, 26), "2f8fd0", shade=vgrad(cy - 26, cy + 28, hexc("6cc8f2"), hexc("1f6fb4")))
    draw(cv, arc(cx - 20, cy + 70, 80, -2.1, -1.5, 2.2), "cdeeff", 0.8)
    draw(cv, arc(cx + 30, cy + 70, 70, -1.7, -1.1, 2.2), "cdeeff", 0.8)
    # lemon slice swim ring
    lx, ly = cx + 5, cy - 2
    draw(cv, ellipse(lx, ly, 62, 26), "f2d230")
    draw(cv, ellipse(lx, ly, 54, 21), "fff2a8")
    draw(cv, ellipse(lx, ly, 34, 12), "3a96d4")
    for k in range(8):
        a = k * math.pi / 4 + 0.2
        draw(cv, capsule(lx + 36 * math.cos(a), ly + 14 * math.sin(a), lx + 51 * math.cos(a), ly + 20 * math.sin(a), 1.6),
             "e8c02a", 0.9)
    # cherry tomato sitting in the ring
    tx, ty = lx, ly - 32
    draw(cv, circle(tx, ty, 34), "e2352b", shade=lambda x, y: mix(hexc("ff6a4a"), hexc("b81f1f"), max(0.0, min(1.0, (y - ty + 34) / 68))))
    draw(cv, circle(tx - 12, ty - 14, 8), "ff9a80", 0.7)
    # front of ring over the tomato bottom
    draw(cv, ellipse(lx, ly + 12, 50, 12), "fff2a8")
    draw(cv, ellipse(lx, ly + 15, 58, 13), "f2d230", 0.6)
    # stem
    for k in range(5):
        a = -math.pi / 2 + (k - 2) * 0.6
        draw(cv, capsule(tx, ty - 32, tx + 14 * math.cos(a), ty - 32 + 9 * math.sin(a), 3), "2f8a2a")
    # face: big happy eyes and grin
    eye(cv, tx - 11, ty - 4, 9, (0.1, -0.3))
    eye(cv, tx + 11, ty - 4, 9, (0.1, -0.3))
    draw(cv, arc(tx, ty + 6, 11, 0.4, 2.7, 2.4), "4a0d0d")
    # arms waving
    draw(cv, polyline([(tx - 30, ty + 6), (tx - 46, ty - 10), (tx - 48, ty - 26)], 3.2), "b81f1f")
    draw(cv, polyline([(tx + 30, ty + 6), (tx + 46, ty - 10), (tx + 50, ty - 26)], 3.2), "b81f1f")


def umbrella(cv, x, base):
    # cocktail umbrella stuck in a grape
    shadow(cv, x, base + 12, 26, 6)
    draw(cv, circle(x, base - 6, 18), "6b3a8e", shade=lambda a, b: mix(hexc("9a5cc0"), hexc("4a2466"), max(0.0, min(1.0, (b - base + 24) / 36))))
    draw(cv, capsule(x, base - 20, x + 10, base - 175, 2.4), "d9b07a")
    tip = (x + 10, base - 182)
    canopy = polygon([tip, (x - 70, base - 135), (x + 95, base - 140)])
    draw(cv, canopy, "ff6fa8")
    draw(cv, polygon([tip, (x - 15, base - 137), (x + 35, base - 139)]), "ffd1e4")
    draw(cv, polygon([tip, (x + 60, base - 140), (x + 95, base - 140)]), "ffd1e4")


# ----------------------------------------------------------------- lighting
def light(cv):
    """Everything is lit by the bulb: multiply by a warm falloff, then add a glow."""
    R, G, B, w = cv.r, cv.g, cv.b, cv.w
    bx, by = BULB[0] * S, BULB[1] * S
    sig2 = (520 * S) ** 2
    g2 = (70 * S) ** 2
    for py in range(cv.h):
        dy2 = (py + 0.5 - by) ** 2
        row = py * w
        for px in range(w):
            d2 = (px + 0.5 - bx) ** 2 + dy2
            k = 0.32 + 1.0 * math.exp(-d2 / sig2)
            i = row + px
            glow = 260.0 * g2 / (d2 + g2)
            R[i] = R[i] * k * 1.08 + glow
            G[i] = G[i] * k * 1.0 + glow * 0.86
            B[i] = B[i] * k * 0.86 + glow * 0.55
    # the bulb itself, a hot core
    draw(cv, circle(BULB[0], BULB[1], 36), "fffbe8", soft=6)
    draw(cv, circle(BULB[0], BULB[1], 24), "ffffff")
    # sun rays
    for k in range(12):
        a = k * math.pi / 6 + 0.26
        if math.sin(a) < -0.5:
            continue
        draw(cv, capsule(BULB[0] + 55 * math.cos(a), BULB[1] + 55 * math.sin(a),
                         BULB[0] + 95 * math.cos(a), BULB[1] + 95 * math.sin(a), 5), "fff2b8", 0.85, soft=3)


def main():
    cv = Canvas(W, H)
    scene(cv)
    light(cv)
    out_dir = os.environ.get("OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "entry.png"), "wb") as f:
        f.write(cv.png())


if __name__ == "__main__":
    main()
