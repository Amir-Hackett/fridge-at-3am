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

W = H = 1024         # output pixels
S = W / 1000.0       # design units (0..1000) -> pixels

BULB = (500.0, 285.0)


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
        x0, y0, x1, y1 = x0 - soft, y0 - soft, x1 + soft, y1 + soft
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
        k0 = math.hypot(lx / a, ly / b)
        k1 = math.hypot(lx / (a * a), ly / (b * b))
        return k0 * (k0 - 1.0) / k1 if k1 > 1e-9 else -m
    e = max(a, b)
    return f, (cx - e, cy - e, cx + e, cy + e)


def egg(cx, cy, a, b, ang=0.0):
    """Egg outline: an ellipse whose far end (+x) is narrower."""
    c, s = math.cos(ang), math.sin(ang)
    m = min(a, b)

    def f(x, y):
        dx, dy = x - cx, y - cy
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        ly = ly / (1.0 - 0.17 * max(-1.0, min(1.0, lx / a)))
        k0 = math.hypot(lx / a, ly / b)
        k1 = math.hypot(lx / (a * a), ly / (b * b))
        return k0 * (k0 - 1.0) / k1 if k1 > 1e-9 else -m
    e = max(a, b) * 1.2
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
XF = [1.0, 0.0, 0.0]   # current group transform: world = local * k + (tx, ty)


def group(k=1.0, tx=0.0, ty=0.0):
    XF[0], XF[1], XF[2] = k, tx, ty


def draw(cv, shape, color, alpha=1.0, shade=None, soft=0.0):
    f, bb = shape
    k, tx, ty = XF
    if k != 1.0 or tx or ty:
        f0, sh0 = f, shade
        f = lambda x, y: f0((x - tx) / k, (y - ty) / k) * k
        if sh0 is not None:
            shade = lambda x, y: sh0((x - tx) / k, (y - ty) / k)
        bb = (bb[0] * k + tx, bb[1] * k + ty, bb[2] * k + tx, bb[3] * k + ty)
        soft = soft * k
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
    draw(cv, polygon([(0, 0), (120, 80), (120, 520), (0, 610)]), "0e1a3a",
         shade=vgrad(0, 610, hexc("1b2d5a"), hexc("0d1733")))
    draw(cv, polygon([(1000, 0), (880, 80), (880, 520), (1000, 610)]), "0e1a3a",
         shade=vgrad(0, 610, hexc("1b2d5a"), hexc("0d1733")))
    draw(cv, polygon([(0, 0), (1000, 0), (880, 80), (120, 80)]), "1a2c58")
    # faint grooves of the shelf supports on the back wall
    for x in (220, 780):
        draw(cv, capsule(x, 110, x, 510, 4), "0a1228", 0.6)

    frost(cv)
    upper_shelf(cv)

    # glass shelf: surface seen from above, then its bright front edge
    draw(cv, polygon([(120, 520), (880, 520), (1010, 815), (-10, 815)]), "1d3566",
         shade=vgrad(520, 815, hexc("1e3768"), hexc("2f528f")))
    # thick glass front edge with a bright rim line and a darker underside
    draw(cv, rrect(-10, 804, 1010, 850, 4), "7fb4d8", shade=vgrad(804, 850, hexc("9fd2ee"), hexc("3f6f99")))
    draw(cv, capsule(-10, 808, 1010, 808, 2.5), "e8f8ff")
    draw(cv, capsule(-10, 828, 1010, 828, 1.5), "cdeeff", 0.5)
    draw(cv, rrect(-10, 850, 1010, 860, 0), "05091a", 0.7)
    # glass sheen on the shelf top
    draw(cv, polygon([(200, 560), (260, 560), (120, 800), (40, 800)]), "bfe6ff", 0.06)
    draw(cv, polygon([(300, 560), (320, 560), (210, 800), (175, 800)]), "bfe6ff", 0.05)

    # crisper drawer below
    draw(cv, rrect(-10, 846, 1010, 1010, 0), "101c3c", shade=vgrad(846, 1000, hexc("152550"), hexc("070d1e")))
    draw(cv, rrect(40, 872, 960, 1060, 30), "2a3f6c", 0.5)
    draw(cv, capsule(360, 910, 640, 910, 11), "0a1226", 0.8)

    group(1.0, 0, 90)
    clock(cv)
    group()

    # --- characters on the shelf (each drawn in its own local frame, then scaled)
    # back row first (further away, smaller), the butter last and biggest
    group(1.15, -134, -168)
    tomato_pool(cv)
    group(1.25, -100, -262)
    egg_on_towel(cv)
    group(1.3, -89, -247)
    umbrella(cv, 330, 690)
    group(1.6, -350, -349)
    butter_on_lounger(cv)
    group()

    door_rack(cv)


def upper_shelf(cv):
    """A glass shelf across the top, seen from just below, with food at rest on it.
    Setting only: no faces, low light."""
    base = 206
    # egg carton
    draw(cv, rrect(150, 160, 340, base, 6), "3c4260")
    for k in range(5):
        draw(cv, ellipse(172 + k * 37, 160, 17, 11), "4a5170")
    draw(cv, capsule(150, 178, 340, 178, 1.5), "2a3048")
    # jar of pickles
    draw(cv, rrect(372, 112, 440, base, 12), "26443e", shade=vgrad(112, base, hexc("2f5a4c"), hexc("1a2e2c")))
    draw(cv, rrect(366, 98, 446, 118, 5), "5a4a32")
    for (x, y) in ((392, 150), (418, 175), (398, 190)):
        draw(cv, ellipse(x, y, 8, 18, 0.3), "3c6a3a", 0.8)
    draw(cv, capsule(380, 125, 380, 195, 3), "9ec8c0", 0.25)
    # covered dish under foil
    draw(cv, ellipse(640, 200, 90, 12), "2c3350")
    dome_f, dome_bb = ellipse(640, 200, 80, 58)
    draw(cv, (lambda x, y: max(dome_f(x, y), y - 200), dome_bb), "5a6582",
         shade=vgrad(140, 200, hexc("6f7a98"), hexc("3a4260")))
    draw(cv, rrect(550, 196, 730, 212, 4), "3a4260")
    draw(cv, polyline([(600, 160), (622, 150), (650, 158), (676, 148)], 1.6), "9aa6c4", 0.5)
    # tall bottle
    draw(cv, rrect(770, 92, 818, base, 14), "3a2238", shade=vgrad(92, base, hexc("4a2c46"), hexc("241428")))
    draw(cv, rrect(784, 44, 804, 100, 6), "3a2238")
    draw(cv, rrect(781, 34, 807, 50, 4), "6a5a7a")
    draw(cv, capsule(778, 110, 778, 190, 2.5), "b08ab0", 0.3)
    # low light up here: it stays setting, the eye goes to the shelf below
    draw(cv, rrect(-10, -10, 858, 204, 0), "070c1c", 0.5)
    # the glass shelf: bright front edge, then its underside receding to the back wall
    draw(cv, polygon([(-10, 222), (1010, 222), (880, 252), (120, 252)]), "a6d4f0", 0.22)
    draw(cv, rrect(-10, 204, 1010, 224, 3), "7fb4d8", shade=vgrad(204, 224, hexc("a9daf4"), hexc("4a7aa4")))
    draw(cv, capsule(-10, 207, 1010, 207, 2), "e8f8ff")


def crystal(cv, x, y, r, alpha=0.8):
    for k in range(3):
        a = k * math.pi / 3 + 0.2
        dx, dy = r * math.cos(a), r * math.sin(a)
        draw(cv, capsule(x - dx, y - dy, x + dx, y + dy, max(1.2, r * 0.09)), "e4f6ff", alpha)
        for sgn in (-1, 1):
            mx, my = x + sgn * dx * 0.55, y + sgn * dy * 0.55
            for t in (-0.6, 0.6):
                b = a + t + (0 if sgn > 0 else math.pi)
                draw(cv, capsule(mx, my, mx + r * 0.3 * math.cos(b), my + r * 0.3 * math.sin(b),
                                 max(1.0, r * 0.06)), "e4f6ff", alpha)


def frost(cv):
    """Cold: frost bloom in the back corners and a few ice crystals."""
    for (x, y, a, b) in ((130, 262, 120, 60), (870, 262, 120, 60), (130, 520, 90, 40), (870, 520, 90, 40)):
        draw(cv, ellipse(x, y, a, b), "cfeaff", 0.16, soft=40)
    draw(cv, rrect(120, 252, 880, 268, 0), "dff2ff", 0.12, soft=8)
    for (x, y, r) in ((165, 300, 16), (232, 276, 10), (150, 360, 9), (835, 300, 15), (770, 280, 9),
                      (850, 365, 10), (160, 480, 8), (842, 470, 8)):
        crystal(cv, x, y, r)
    # ice crust along the back of the shelf
    for k in range(14):
        x = 140 + k * 53
        draw(cv, ellipse(x, 520, 30, 6), "dff2ff", 0.25, soft=4)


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
    # door liner seen from inside, with its rounded inner edge
    draw(cv, polygon([(858, -10), (1010, -10), (1010, 1010), (858, 1010)]), "17264c",
         shade=vgrad(0, 1000, hexc("1e3260"), hexc("0b1430")))
    draw(cv, capsule(860, -10, 860, 1010, 4), "3a5488")
    # upper bin: milk carton and two bottles behind the rail
    draw(cv, rrect(960, 300, 990, 520, 10), "2f5a32", shade=vgrad(300, 520, hexc("3d7440"), hexc("1f3e22")))
    draw(cv, rrect(967, 262, 983, 305, 5), "2f5a32")
    draw(cv, rrect(964, 252, 986, 266, 3), "c9a64a")
    draw(cv, rrect(872, 300, 950, 520, 6), "e9eef6", shade=vgrad(300, 520, hexc("f4f7fb"), hexc("c6cfdd")))
    draw(cv, polygon([(872, 300), (911, 262), (950, 300)]), "d4dbe8")
    draw(cv, rrect(905, 250, 917, 266, 2), "d4dbe8")
    draw(cv, rrect(872, 378, 950, 422, 0), "3b78c4")
    draw(cv, circle(911, 400, 13), "e9eef6")
    draw(cv, rrect(994, 330, 1012, 520, 6), "7a2a2a")
    # the rail and the clear front of the bin
    draw(cv, rrect(864, 455, 1010, 540, 8), "8fc3e6", 0.4)
    draw(cv, capsule(864, 455, 1010, 455, 5), "c9ecff")
    draw(cv, capsule(864, 538, 1010, 538, 3), "6f9fc6")
    # lower bin: jar tops behind its rail
    draw(cv, rrect(880, 700, 940, 790, 10), "6a2a22")
    draw(cv, rrect(884, 690, 936, 706, 4), "c9c2b0")
    draw(cv, rrect(952, 690, 1004, 790, 10), "c7a63a", 0.9)
    draw(cv, rrect(864, 745, 1010, 815, 8), "8fc3e6", 0.4)
    draw(cv, capsule(864, 745, 1010, 745, 5), "c9ecff")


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
    eg = egg(cx, 618, 80, 58, -math.pi / 2 - 0.32)
    draw(cv, eg, "fbf4e6", shade=lambda x, y: mix(hexc("fffef9"), hexc("d8cbb4"), max(0.0, min(1.0, (x - 150) / 130))))
    draw(cv, ellipse(cx - 22, 585, 14, 30, -0.3), "ffffff", 0.8, soft=5)
    # face, tilted with the lean
    shades(cv, cx + 4, 600, 14, 5, -0.32)
    draw(cv, arc(cx + 10, 616, 15, 0.4, 2.6, 2.6), "5a3a2a")
    # a little arm resting on its belly
    draw(cv, arc(cx + 18, 640, 20, -0.2, 1.9, 4.2), "d8cbb4")


def butter_on_lounger(cv):
    cx = 515
    shadow(cv, cx, 712, 170, 20)
    # lounger: lettuce leaf. Legs, then the leaf bed with a raised back on the left.
    for lx in (400, 640):
        draw(cv, capsule(lx, 670, lx - 10, 710, 4), "9aa6b8")
    draw(cv, capsule(398, 684, 650, 684, 3), "8a96aa")
    leaf = polygon([(352, 596), (388, 578), (432, 636), (668, 636), (700, 652), (672, 680), (420, 680), (356, 642)])
    LG, DG = hexc("8be06a"), hexc("3f9a36")
    draw(cv, leaf, "5fbf4a", shade=vgrad(578, 680, LG, DG))
    # ruffled lettuce edge
    for k in range(14):
        x = 425 + k * 19
        draw(cv, ellipse(x, 680, 12, 6, 0.3 * (1 if k % 2 else -1)), "3f9a36")
    for (x, y, ang) in ((352, 612, 1.3), (356, 632, 1.0), (366, 592, 1.7), (382, 580, 2.2), (700, 660, -0.9)):
        draw(cv, ellipse(x, y, 11, 6, ang), "5fbf4a", shade=vgrad(570, 690, LG, DG))
    # pale midrib and veins
    draw(cv, polyline([(362, 612), (430, 660), (690, 664)], 3.2), "d6f7bf", 0.9)
    for k in range(10):
        x = 440 + k * 24
        draw(cv, capsule(x, 664, x + 12, 684, 1.8), "c6f5a8", 0.8)

    # melted puddle dripping off the lounger and onto the glass
    draw(cv, ellipse(560, 708, 110, 16), "f3c63a")
    draw(cv, ellipse(545, 704, 60, 7), "ffe58a", 0.8)
    # short drips hanging off the leaf, with drops falling
    for (x, y1) in ((520, 694), (585, 698)):
        draw(cv, capsule(x, 684, x, y1, 4), "f3c63a")
        draw(cv, ellipse(x, y1 + 9, 3.5, 5), "f3c63a")

    # the butter: a chunky block bent over the backrest, going soft at the edges
    Y0, Y1, Y2 = hexc("fff3a6"), hexc("ffd84a"), hexc("e8a923")
    top = polygon([(392, 566), (410, 546), (470, 588), (672, 588), (654, 606), (452, 606)])
    draw(cv, top, Y0)
    end = polygon([(654, 606), (672, 588), (672, 642), (654, 664)])
    draw(cv, end, Y2)
    front = polygon([(392, 566), (452, 606), (654, 606), (654, 664), (432, 664), (380, 622)])
    draw(cv, front, Y1, shade=vgrad(566, 664, hexc("ffe46a"), hexc("f2bd32")))
    # sagging melt bulges along the bottom edge
    draw(cv, ellipse(560, 662, 96, 11), Y1, shade=vgrad(650, 674, hexc("f8cc40"), hexc("e8a923")))
    # melted butter pouring off the far end of the lounger into the puddle
    draw(cv, polygon([(654, 626), (672, 614), (680, 640), (684, 668), (676, 684), (662, 684), (654, 664)]),
         "f6c83e", shade=vgrad(614, 684, hexc("ffd84a"), hexc("eeb52c")))
    draw(cv, ellipse(669, 684, 10, 8), "eeb52c")
    draw(cv, ellipse(669, 702, 4, 6), "f3c63a")
    draw(cv, capsule(470, 600, 640, 600, 3), "fffbe0", 0.9)
    # face on the raised end
    shades(cv, 413, 598, 14, 5, 0.58)
    draw(cv, arc(410, 622, 13, 0.9, 2.9, 2.6), "7a4a12")
    # sweat drops: it is getting a little too much sun
    draw(cv, ellipse(452, 575, 5, 8), "fffbe0")
    draw(cv, ellipse(372, 600, 4, 7), "fffbe0")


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
    g2 = (55 * S) ** 2
    for py in range(cv.h):
        dy2 = (py + 0.5 - by) ** 2
        row = py * w
        for px in range(w):
            d2 = (px + 0.5 - bx) ** 2 + dy2
            k = 0.36 + 1.0 * math.exp(-d2 / sig2)
            i = row + px
            glow = 210.0 * g2 / (d2 + g2)
            R[i] = R[i] * k * 1.08 + glow
            G[i] = G[i] * k * 1.0 + glow * 0.86
            B[i] = B[i] * k * 0.86 + glow * 0.55
    # bulb housing: a dark cap lit from below
    bx, by = BULB
    draw(cv, rrect(bx - 75, by - 70, bx + 75, by - 30, 14), "2a3350",
         shade=vgrad(by - 70, by - 30, hexc("1c2440"), hexc("5a6688")))
    draw(cv, rrect(bx - 60, by - 38, bx + 60, by - 18, 8), "7c88a8")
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
