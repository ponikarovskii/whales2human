"""Own bearings from the public sound, compared with the table of #1782. No code of that pull request is used.

python3 far_own_check.py SOUND_FOLDER far-test.csv.gz

SOUND_FOLDER holds these ten recordings, pinned in far-sha256.csv: AMAR510.20190409T192139Z, 20190412T192139Z, 20190417T170139Z,
20190417T232139Z, 20190505T080139Z and AMAR511.20181108T230104Z, 20181108T232104Z, 20181108T234104Z, 20181109T000104Z, 20181109T004104Z."""
import csv, gzip, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

FS, UP, HALF = 16000, 16, 32
E = .589 / (2 * 2 ** .5)
POS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) * E          # a regular tetrahedron, as published
PAIR = [(i, j) for i in range(4) for j in range(i + 1, 4)]
D = np.array([POS[j] - POS[i] for i, j in PAIR]); PINV = np.linalg.pinv(D)
BAND = butter(4, [2000, 7600], "band", fs=FS, output="sos")
turn = lambda x: (np.asarray(x) + 180) % 360 - 180


def clicks(path):
    """Time, direction, misfit of the six delays (samples), middle frequency (kHz), loudness over the noise (dB)."""
    x = sosfiltfilt(BAND, sf.read(path, dtype="float32", always_2d=True)[0].T, axis=1)
    e = np.convolve((x ** 2).sum(0), np.ones(16) / 16, "same")
    n = len(e) // FS
    floor = np.repeat(np.median(e[:n * FS].reshape(n, FS)[:, ::7], 1), FS)
    e = e[:len(floor)]
    big = np.flatnonzero((e[1:-1] > 12 * floor[1:-1]) & (e[1:-1] >= e[:-2]) & (e[1:-1] > e[2:])) + 1
    keep, last = [], -10 ** 9
    for i in big:
        if i - last < 128:
            if e[i] > e[last]:
                keep[-1] = last = i
        else:
            keep.append(i); last = i
    k = np.array([i for i in keep if HALF < i < x.shape[1] - HALF])
    w = np.hanning(2 * HALF)
    S = np.stack([x[:, i - HALF:i + HALF] * w for i in k])                               # click, channel, sample
    F = np.fft.rfft(S, 4 * HALF)
    f = np.fft.rfftfreq(4 * HALF, 1 / FS)
    p = (abs(F) ** 2).sum(1)
    mid = (p * f).sum(1) / p.sum(1) / 1000
    lag = np.arange(-8 * UP, 8 * UP + 1)
    tau = np.zeros((len(k), 6))
    for q, (i, j) in enumerate(PAIR):
        c = np.fft.irfft(F[:, j] * np.conj(F[:, i]), 4 * HALF * UP)[:, lag]
        m = np.clip(c.argmax(1), 1, len(lag) - 2)
        a, b, d = (c[np.arange(len(m)), m + s] for s in (-1, 0, 1))
        tau[:, q] = (lag[m] + .5 * (a - d) / (a - 2 * b + d)) / UP
    s = tau @ PINV.T                                                                     # samples per metre
    return k / FS, s, abs(tau - s @ D.T).max(1), mid, 10 * np.log10(e[k] / floor[k])


def shape(S):
    """The real array is no perfect tetrahedron. Every plane wave has one speed, so the measured vectors lie on an ellipsoid: s' Q s = 1.
    Fitted with a weak pull to the sphere, for directions that few clicks came from. Returns the matrix that makes them unit vectors."""
    s = S * 1500 / FS
    X = np.c_[s[:, 0] ** 2, s[:, 1] ** 2, s[:, 2] ** 2, 2 * s[:, 0] * s[:, 1], 2 * s[:, 0] * s[:, 2], 2 * s[:, 1] * s[:, 2]]
    e, w = np.array([1, 1, 1, 0, 0, 0.]), np.ones(len(s))
    for _ in range(50):
        q = e + np.linalg.solve((X * w[:, None]).T @ X + PULL * len(s) * np.eye(6), (X * w[:, None]).T @ (1 - X @ e))
        w = 1 / (1 + ((X @ q - 1) / .05) ** 2)
    Q = np.array([[q[0], q[3], q[4]], [q[3], q[1], q[5]], [q[4], q[5], q[2]]])
    v, V = np.linalg.eigh(Q)
    return V @ np.diag(v ** .5) @ V.T * 1500 / FS, np.median(abs(X @ q - 1)) / 2


PULL, TILT = 1e-3, True


def main(folder, table):
    rows = defaultdict(list)
    with gzip.open(table, "rt") as f:
        for r in csv.DictReader(f):
            if r["tilt"] == "0":
                rows[r["recording"], int(r["whale"])].append((float(r["second"]), float(r["bearing"])))
    files = sorted(Path(folder).glob("*.flac"))
    K = {}
    for p in files:
        t, s, off, mid, loud = clicks(p)
        size = np.linalg.norm(s, axis=1) * 1500 / FS
        ok = (off < .5) & (mid < 4.6) & (abs(size - 1) < .35)
        K[p.stem] = t[ok], s[ok], loud[ok]
        print(p.stem, len(t), "clicks,", ok.sum(), "with one clear direction, middle speed error", f"{np.median(size[ok]) - 1:+.3f}")
    for unit in sorted({x.split(".")[0] for x in K}):
        M, left = shape(np.concatenate([v[1][np.argsort(-v[2])[:1500]] for n, v in K.items() if n.startswith(unit)]))
        print(f"\n{unit}: shape of the array fitted, speed right to {left:.1%} for the middle click")
        K.update({n: (v[0], v[1] @ M, v[2]) for n, v in K.items() if n.startswith(unit)})
        U = np.concatenate([v[1][np.argsort(-v[2])[:400]] for n, v in K.items() if n.startswith(unit)])
        U /= np.linalg.norm(U, axis=1)[:, None]
        w = np.ones(len(U))
        for _ in range(50):                                                              # far whales lie near the horizon of a shallow recorder
            up = np.linalg.eigh((U * w[:, None]).T @ U)[1][:, 0]
            w = 1 / (1 + (U @ up / .1) ** 2)
        mine = [(name, whale, sec, brg, K[name][1][(K[name][0] >= sec - 30) & (K[name][0] < sec + 30)]) for (name, whale), v in sorted(rows.items())
                if name in K and name.startswith(unit) for sec, brg in v]
        near = lambda x, g: (abs(turn(x - g)) < 3).sum()

        def look(up):
            a = np.cross(up, [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(up, a)
            P = [(n, w, sec, brg, np.degrees(np.arctan2(s @ b, s @ a))) for n, w, sec, brg, s in mine]
            z = np.concatenate([np.bincount(((turn(sign * az - brg) + 180) // 2).astype(int) % 180, minlength=180).clip(max=30)[None] for sign in (1, -1) for *_, brg, az in P]).reshape(2, len(P), 180).sum(1)
            sign, g = (1, -1)[z.max(1).argmax()], 2 * z.max(0).argmax() - 179
            score, g = max((sum(min(near(az, sign * (brg + g + e)), 30) for *_, brg, az in P), g + e) for e in range(-3, 4))
            return score, sign, g, P

        best = look(up)
        if TILT and np.mean([near(az, best[1] * (brg + best[2])) >= 12 for *_, brg, az in best[3]]) < .9:   # few directions leave the vertical open: try others
            rng = np.random.default_rng(1)
            for size in (.5, .25, .1, .05):
                for _ in range(60):
                    v = up + size * rng.normal(size=3); v /= np.linalg.norm(v)
                    r = look(v)
                    if r[0] > best[0]:
                        best, up = r, v
            print("  the vertical was fitted to the table too")
        P = best[3]
        _, sign, g0 = best[:3]
        g0 *= sign
        hit = lambda g: np.mean([near(az, sign * brg + g) >= 12 for *_, brg, az in P])
        far = [hit(g0 + d) for d in range(15, 346, 5)]
        print(f"{len(P)} table rows. Turned by one angle ({'same' if sign > 0 else 'mirrored'} sense): 12 clicks or more within 3 degrees in {hit(g0):.0%} of rows; at other angles {np.mean(far):.0%}, at most {max(far):.0%}")
        own = defaultdict(list)
        for name, whale, sec, brg, az in P:
            c = sign * brg + g0
            for _ in range(5):
                m = az[abs(turn(az - c)) < 3]
                if len(m) < 5:
                    break
                c = c + np.median(turn(m - c))
            if len(m) >= 5:
                own[name, whale].append((sec, brg, sign * (c - g0)))
        gaps = []
        for key, v in own.items():
            v = np.array(v); d = turn(v[:, 2] - v[:, 1]); gaps += list(d)
            if len(v) >= 4:
                slope = lambda y: np.polyfit(v[:, 0] / 60, y, 1)[0]
                print(f"  {key[0]} whale {key[1]}: {len(v)} of {len(rows[key])} rows, mine minus table {np.median(d):+.1f} (scatter {np.std(d):.2f}), drift table {slope(v[:, 1]):+.2f}, mine {slope(v[:, 1] + d):+.2f} degrees a minute")
        gaps = np.array(gaps)
        print(f"  all rows: middle difference {np.median(gaps):+.2f}, half within {np.median(abs(gaps - np.median(gaps))):.2f}, largest {abs(gaps - np.median(gaps)).max():.1f} degrees")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
