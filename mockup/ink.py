"""Paper geometry helpers with absolute dimensions in mm, y down."""

from math import atan2, degrees

import numpy as np
from reportlab.lib.units import mm

from prototype import paper as P

from . import folds as f

PALETTE = {
    "crown": "#F9A54D",
    "back": "#ADBECE",
    "top": "#F5F6F5",
    "wing": "#F9F9F7",
    "side": "#BCCCD7",
    "socket": "#4A596A",
    "bezel": "#677789",
    "return": "#395064",
}
CUT = "#192C3C"
VALLEY = "#1F737A"
RIDGE = "#A96422"
MILD = "#718F9B"
ICE = "#DDF2F0"
MARK = "#F19438"
TAG = "#00747E"
COBALT = "#285C8C"
BLACK = "#000000"
VOID = "#132433"
THIN = 0.15


def line(b, x, y, ink=CUT, w=THIN, dash=None):
    b.line(*x, *y, ink, w, dash)


def titles(b, title, name, note):
    if b.n:
        b.c.showPage()
    b.n += 1
    key = f"page_{b.n:02d}"
    b.c.bookmarkPage(key)
    b.c.addOutlineEntry(title, key, level=0)
    b.label(11, 13.3, "AIR-A   /   P1", 10, "K")
    b.label(48, 13.3, name, 9.3, "K", TAG, limit=110)
    b.label(286, 13.3, note, 8.5, "M", P.INK, "r", 119)
    b.line(11, 16, 286, 16, P.LINE, 0.17)
    b.line(11, 16, 31, 16, MARK, 0.68)
    b.label(286, 199.9, f"{b.n:02d} / {b.total:02d}", 8.3, "K", P.MUTED, "r")


def lower(b, legend=True):
    b.rule(12, 196, 100)
    b.label(121, 198, "100%   ·   A4", 8.5, "K", P.INK)
    if legend:
        for i, k in enumerate(["Рез", "От себя", "К себе", "Окно"]):
            x = 149 + i * 29
            line(b, (x, 197), (x + 8, 197), *style(i))
            b.label(x + 10, 198, k, 8.2, "M", P.MUTED)


def style(which, shade=False):
    return [
        (CUT, 0.18, None),
        ("#FBC887" if shade else RIDGE, 0.17, [2.8, 1.15]),
        ("#85E0EF" if shade else VALLEY, 0.17, [3.2, 0.8, 0.55, 0.8]),
        (COBALT, 0.19, [0.5, 0.62]),
    ][which]


def fold(b, u, v, theta, shade=False):
    if abs(theta) > 1.0e-6:
        line(b, u, v, *style(1 if theta > 0 else 2, shade))


def note_edge(b, m, n, txt, size=6.9, color=CUT, mid=0.5, shift=0.0, face="K"):
    u = f.unit(n - m)
    q = m * (1 - mid) + n * mid + shift * np.array([u[1], -u[0]])
    if u[0] < 0:
        u = -u
    b.c.saveState()
    b.c.translate(q[0] * mm, (P.H - q[1]) * mm)
    b.c.rotate(-degrees(atan2(u[1], u[0])))
    b.c.setFont("Air" + face, size)
    b.color(color, None, 0)
    b.c.drawCentredString(0, -size * 0.34, txt)
    b.c.restoreState()


def mark(b, q, text, chip=P.WHITE, ink=P.INK, r=1.77):
    b.disk(*q, r, chip, None)
    b.label(q[0], q[1] + 0.76, text, 6.6, "K", ink, "c")
