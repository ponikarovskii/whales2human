"""Does a male that makes slow clicks go back to hunting less often than other whales that have been silent for as long?

    python3 caller.py clicks WORK        clicks with directions from the 275 recordings of 2023 that have a bout, the sound is not kept
    python3 caller.py score WORK         the comparison

Exploratory. Only 2023 is used. One rule for the caller and for the whales he is compared with, and only clicks from before each moment."""
import csv
import hashlib
import io
import json
import os
import sys
from collections import defaultdict, namedtuple
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "adeon")]
import lander
import slow

STEP, BEAM, APART, LEAST = 5, 6, 15, 20      # s, degrees round a direction, degrees from every slow clicker, hunting clicks before
turn = slow.turn
Rec = namedtuple("Rec", "name seconds t az")
Moment = namedtuple("Moment", "name when i silent share hunts")


# ------------------------------------------------------------------ clicks and rows of slow clicks
def clicks(a):
    """Clicks with directions, and at every fifth second the rows of slow clicks that the clicks before it show"""
    row, out = a
    if os.path.exists(out):
        return
    import soundfile as sf
    raw = lander.fetch(row["file"])
    assert hashlib.sha256(raw).hexdigest() == row["sha256"], row["recording"]
    with sf.SoundFile(io.BytesIO(raw)) as f:
        x = f.read(-1, dtype="float32").T
    d = np.zeros((0, 10))
    if not lander.quiet(x, lander.SOS)[0]:
        d = lander.usable(lander.detect(x)[0]).astype("f4")
    seconds, rows = x.shape[1] // lander.FS, []
    cal = {k: np.array(v) for k, v in json.loads((HERE / "array.json").read_text())["2023"].items()}
    t = az = np.zeros(0)
    if len(d) > 5:
        d, u = lander.directions(d, cal, 11.8)
    if len(d) > 5:
        o = np.argsort(d[:, 0].astype(float), kind="stable")
        t, az, s, low = d[o, 0].astype(float), lander.azel(u, cal["up"])[0][o], d[o, 1], d[o, 9]
        for i in range(5, seconds // STEP + 1):
            n = np.searchsorted(t, i * STEP)
            if n >= 5 and (n > np.searchsorted(t, (i - 1) * STEP) or i == 5):
                rows += [(i, v[5], v[0], v[1]) for v in slow.bouts(t[:n], az[:n], s[:n], low[:n])]
    np.savez(out + ".tmp.npz", t=t, az=az, seconds=seconds, rows=np.array(rows).reshape(-1, 4))
    os.replace(out + ".tmp.npz", out)


# ------------------------------------------------------------------ one rule for everybody
def hunting(t):
    """Clicks of a hunting row: those within 0.25 s after another are its echoes, then a neighbour 0.4 to 1.6 s away"""
    if len(t) < 2:
        return t[:0]
    keep = [0]
    for i in range(1, len(t)):
        if t[i] - t[keep[-1]] > .25:
            keep.append(i)
    ok = (np.diff(t[keep]) >= .4) & (np.diff(t[keep]) <= 1.6)
    return t[keep][np.r_[False, ok] | np.r_[ok, False]]


def steps(rec, az):
    """Hunting clicks in every 5 s from one direction"""
    return np.histogram(hunting(rec.t[abs(turn(rec.az - az)) < BEAM]), np.arange(0, rec.seconds + STEP, STEP))[0]


def moment(rec, when, i, az):
    """Silence in steps, and share of steps with hunting (two clicks or more), before step i. None after fewer than 20 hunting clicks or 20 s"""
    n = steps(rec, az)
    on = np.flatnonzero(n[:i] >= 2)
    if n[:i].sum() < LEAST or not len(on) or i - 1 - on[-1] < 4:
        return None
    return Moment(rec.name, when, i, i - 1 - on[-1], len(on) / i, n >= 2)


def others(rec, i, callers):
    """Directions with 20 clicks before step i, 15 degrees or more from every slow clicker known by then"""
    m = rec.t < i * STEP
    for c in callers:
        m &= abs(turn(rec.az - c)) > APART
    az, g, out = rec.az[m], np.arange(-180, 180, 2.), []
    n = (abs(turn(az[:, None] - g)) < BEAM).sum(0) if len(az) else np.zeros(1)
    while n.max() >= LEAST:
        c = g[n.argmax()]
        near = az[abs(turn(az - c)) < BEAM][-20:]
        out.append(float(turn(c + np.median(turn(near - c)))))
        n[abs(turn(g - c)) < 13] = 0
    return out


def recording(path):
    """The slow clicker when his row is first known and when it has been over for 20 s. The others every 10 s"""
    z = np.load(path)
    rec, live, mine, pool, known = Rec(path.stem, int(z["seconds"]), z["t"], z["az"]), [], [], [], defaultdict(list)
    for r in z["rows"]:
        known[int(r[0])].append(r[1:])
    def own(o, when, i):
        near = rec.az[(rec.t < i * STEP) & (abs(turn(rec.az - o["az"])) < BEAM)][-20:]
        mine.append(moment(rec, when, i, float(turn(o["az"] + np.median(turn(near - o["az"]))))))
    for i in range(5, rec.seconds // STEP + 1):
        for az, first, last in known[i]:
            o = next((o for o in live if abs(turn(o["az"] - az)) < 10 and first <= o["last"] + 20), None)
            if o:
                o["last"] = max(o["last"], last)
            else:
                live.append(dict(az=az, last=last, over=False))
                own(live[-1], "known", i)
        for o in live:
            if not o["over"] and i * STEP - o["last"] >= 20:
                o["over"] = True
                own(o, "over", i)
        if i >= 8 and i % 2 == 0:
            pool += [moment(rec, "other", i, a) for a in others(rec, i, [o["az"] for o in live])]
    return [m for m in mine if m], [m for m in pool if m]


def compare(mine, pool, when, wait, window, draws=20000):
    """Each slow clicker beside other whales silent for as long (factor 1.5) and as active before (factor 2), recordings alike in weight"""
    a, b, rng = wait // STEP, (wait + window) // STEP, np.random.default_rng(0)
    pool = [p for p in pool if len(p.hunts) >= p.i + b]
    name, silent, share = np.array([p.name for p in pool]), np.array([p.silent for p in pool]), np.array([p.share for p in pool])
    y, n, seen, base, chance = np.array([p.hunts[p.i + a:p.i + b].any() for p in pool]), 0, 0, 0, np.zeros(draws)
    for c in mine:
        if c.when != when or len(c.hunts) < c.i + b:
            continue
        m = (silent >= c.silent / 1.5 - 1e-9) & (silent <= c.silent * 1.5 + 1e-9) & (share >= c.share / 2) & (share <= c.share * 2)
        p = np.array([y[m & (name == k)].mean() for k in np.unique(name[m])])
        if len(p) < 3:
            continue
        n, seen, base = n + 1, seen + c.hunts[c.i + a:c.i + b].any(), base + p.mean()
        chance += rng.random(draws) < p[rng.integers(0, len(p), draws)]
    return n, int(seen), base, (1 + (chance <= seen).sum()) / (1 + draws)


if __name__ == "__main__":
    work = Path(sys.argv[2])
    if sys.argv[1] == "clicks":
        work.mkdir(exist_ok=True)
        with_bout = {r["recording"] for r in csv.DictReader(open(HERE / "2023-bouts.csv"))}
        jobs = [(r, str(work / (r["recording"] + ".npz"))) for r in csv.DictReader(open(HERE / "sha256.csv")) if r["recording"] in with_bout]
        with Pool(8) as p:
            p.map(clicks, jobs, chunksize=1)
    else:
        files = sorted(f for f in work.glob("AMAR700*.npz") if ".tmp" not in f.name)
        with Pool(8) as p:
            out = p.map(recording, files, chunksize=2)
        mine, pool = [m for a, b in out for m in a], [m for a, b in out for m in b]
        print(f"{len(files)} recordings of 2023, other whales in {len({m.name for m in pool})}, {len(pool)} of their moments\n")
        print(f"{'seen when':<34}{'hunts again':<18}{'cases':>6}{'seen':>6}{'others':>8}{'chance of as few':>18}")
        for when, what in ("known", "the row is first known"), ("over", "20 s after the last slow click"):
            for wait, window in (0, 60), (0, 120), (30, 120), (60, 120), (0, 180):
                n, seen, base, p = compare(mine, pool, when, wait, window)
                print(f"{what:<34}{f'{wait} to {wait + window} s later':<18}{n:>6}{seen:>6}{base:>8.1f}{p:>18.2f}")
