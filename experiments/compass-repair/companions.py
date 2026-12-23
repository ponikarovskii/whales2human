"""Which sensor is wrong on sw14_106b, sw14_114b and sw14_119b? The two repairs are mirror images, so ask a companion.

    python3 companions.py DATA CODAS.csv     DATA holds the 27 prh files of S06 v2, CODAS.csv is the S19A table

Tagged companions of one day point the same way more than strangers do (T-1614). Every sound pair is scored as it is and
with one whale mirrored. The faulty tags are scored after either repair. Written after the table of T-1614 was seen."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

BAD = "sw14_106b", "sw14_114b", "sw14_119b"
PAIRS = ("sw14_106a sw14_106b", "sw14_114a sw14_114b", "sw14_119a sw14_119b", "sw15_078a sw15_078b", "sw15_078a sw15_078c",
         "sw15_078b sw15_078c", "sw15_090a sw15_090b", "sw15_091a sw15_091b", "sw15_100a sw15_100b")
# Seconds between tags of a date from calls that both list (tagged-course/course.py). 106, 114 and 100 share none: attachment times.
CLOCK = {"sw14_119a": 0, "sw14_119b": 1870.2, "sw15_078a": 0, "sw15_078b": 1224.3, "sw15_078c": 2466.9,
         "sw15_090a": 0, "sw15_090b": 1449.8, "sw15_091a": 0, "sw15_091b": 2000.2}
PLACES = {"below 100 m": (100, 9999), "at the surface, above 6 m": (-99, 6)}
STEP, LEAST = 60, 30                            # s, minutes for a stranger to count
unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)


def frame(a, m):
    z = unit(a)
    y = unit(np.cross(z, m))
    return np.stack([z, y, np.cross(z, y)], -1)


def course(file, how):
    """Per second: depth, and the horizontal part of the whale's long axis as a complex number, from gravity and field alone"""
    d = loadmat(file, variable_names=["p", "A", "M", "Aw", "Mw", "head"])
    p, A, M, Aw, Mw = d["p"].ravel(), *(d[k].astype(float) for k in ("A", "M", "Aw", "Mw"))
    if how in ("magnetometer", "accelerometer"):
        turn = np.einsum("nij,nkj->nik", frame(Aw, Mw), frame(A, M))       # tag to whale, as the authors turned it
        Mw = np.einsum("nij,nj->ni", turn, M * [-1, 1, 1])
    if how in ("mirrored", "accelerometer"):
        Aw, Mw = Aw * [1, -1, 1], Mw * [1, -1, 1]
    up = unit(Aw)
    north = unit(Mw - (Mw * up).sum(1, keepdims=True) * up)
    ahead = [1, 0, 0] - up[:, :1] * up
    v = (ahead * north).sum(1) - 1j * (ahead * np.cross(north, up)).sum(1)
    if how == "as released":
        assert np.nanmax(abs(np.angle(v * np.exp(-1j * d["head"].ravel())))[abs(v) > .2]) < .02   # the published heading
    n = len(p) // 10
    return p[:n * 10].reshape(n, 10).mean(1), v[:n * 10].reshape(n, 10).mean(1)


def alike(a, b, lag, low, high):
    """+1 the same way, 0 unrelated, -1 opposite, over whole minutes with both whales between two depths. b starts lag s after a"""
    lag = int(round(lag))
    a, b = [x[max(lag, 0):] for x in a], [x[max(-lag, 0):] for x in b]
    n = min(len(a[0]), len(b[0])) // STEP
    x, y = ([w[:n * STEP].reshape(n, STEP) for w in c] for c in (a, b))
    u, v = x[1].mean(1), y[1].mean(1)
    ok = np.isfinite(u * v)
    for w in x, y:
        ok &= (w[0].min(1) >= low) & (w[0].max(1) < high)
    z = (u * v.conj())[ok]
    return (z.real.sum() / abs(z).sum() if len(z) else np.nan), len(z)


if __name__ == "__main__":
    folder, on = Path(sys.argv[1]), {}
    for r in csv.DictReader(open(sys.argv[2], encoding="utf-8")):
        if r["TagOnTime"]:
            on[r["Tag"][2:]] = np.dot([3600, 60, 1], [int(x) for x in r["TagOnTime"].split(":")])
    names = sorted({t for p in PAIRS for t in p.split()})
    load = lambda t, how: course(next(folder.rglob(t + "prh10.mat")), how)
    plain = {t: load(t, "as released") for t in names if t not in BAD}
    for place, depths in PLACES.items():
        print(f"\n{place:<46}companion  strangers  above strangers")
        for a, b in (p.split() for p in PAIRS):
            lag = CLOCK[b] - CLOCK[a] if a in CLOCK else on[b[5:]] - on[a[5:]]
            for how in ("magnetometer", "accelerometer") if b in BAD else ("as released", "mirrored"):
                B = load(b, how)
                s, n = alike(plain[a], B, lag, *depths)
                far = [alike(plain[o], B, k, *depths) for o in plain if o[:8] != b[:8] for k in range(-14400, 14401, 1800)]
                far = np.array([x for x, m in far if m >= LEAST])
                print(f"{a} {b} {n:>4} min {how:<14}{s:>+11.2f}{far.mean():>+11.2f}{(far < s).mean():>12.0%}")
