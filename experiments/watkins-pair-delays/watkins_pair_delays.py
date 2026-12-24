"""Arrival delays between two hydrophones on one clock, from the published click times of the Watkins masters.

Exploratory, no plan was committed before it. Reads click times only, no audio.
  --peaks   folder with the peak lists of #1818 and #2095 (w04-master-recount-peaks, w04-order-align-peaks, -peaks-c)
  --vachon  S28V rsos211737_si_002.xlsx, sheet FULL
  --anchors experiments/w04-order-align-anchors.csv of #2095 (coda start times)
  --out     per-coda delay table

1. codas: every S28V coda placed by #2095 is refitted on each channel (every gap within 1.5 ms). The delay of a click
   is its time on the second channel minus its time on the first. One direction gives the same delay for every click.
2. openings: clicks are grouped by delay alone, without S28V. Counts nine-click W01 openings per tape under the
   rule of experiments/w01-watkins-gap/GATE.md (clicks one to nine only). Control: second channel shifted in time.
Needs numpy. Run with python3 -I.
"""
import argparse
import csv
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from statistics import median

import numpy as np

CH = {'81031': ['81031CH1', '81031CH2'], '81032': ['81032CH1', '81032CH2'],
      '84015': ['84015hi1', '84015hi2', '84015hi3', '84015hi4'],
      '90009': ['90009C12L', '90009C12R', '90009C34L', '90009C34R'],
      '90033': ['90033C12L', '90033C12R', '90033C34L', '90033C34R'],
      **{t: [f'{t}CH{i}' for i in (1, 2, 3, 4)] for t in ('90036', '90039', '90040')}}
TOL_GAP, NEAR = .0015, .9                                  # s: coda fit, search around the published start
MAXD, TOL, WIN, SIL, ACTIVE = .045, .0003, 1.0, .6, 3.0    # s: largest delay, same delay, support, silence, track


def peaks(folder, name):
    lines = (Path(folder) / f'{name}.txt').read_text().splitlines()
    fs, n = map(int, re.search(r'(\d+) Hz \| (\d+) samples', lines[0]).groups())
    return np.array([int(v) for x in lines[2:] for v in x.split()]) / fs, n / fs


def s28v_gaps(path, want):
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    z = zipfile.ZipFile(path)
    text = [''.join(t.text or '' for t in s.iter(ns + 't')) for s in ET.fromstring(z.read('xl/sharedStrings.xml'))]
    names = [s.get('name') for s in ET.fromstring(z.read('xl/workbook.xml')).iter(ns + 'sheet')]
    head, out = None, {}
    for _, r in ET.iterparse(z.open(f"xl/worksheets/sheet{names.index('FULL') + 1}.xml")):
        if r.tag != ns + 'row':
            continue
        d = {}
        for c in r.iter(ns + 'c'):
            v = c.find(ns + 'v')
            if v is not None:
                d[re.match('[A-Z]+', c.get('r')).group()] = text[int(v.text)] if c.get('t') == 's' else v.text
        r.clear()
        if head is None:
            head = d
            continue
        row = {head[k]: v for k, v in d.items() if k in head}
        num = row['coda#'].split('.')[0]
        if num in want:
            out[num] = [float(row[h]) for h in head.values() if re.fullmatch(r'ICI\d+', h) and float(row.get(h, 0)) > 0]
    return out


def fits(t, gaps, lo, hi):
    out = []
    for s in t[(t > lo) & (t < hi)]:
        seq = [s]
        for g in gaps:
            i = np.searchsorted(t, seq[-1] + g)
            near = [t[j] for j in (i - 1, i) if 0 <= j < len(t)]
            b = min(near, key=lambda v: abs(v - seq[-1] - g))
            if abs(b - seq[-1] - g) > TOL_GAP:
                break
            seq.append(b)
        else:
            out.append(np.array(seq))
    return out


def coda_delay(ta, tb, gaps, s, shift=0.0):
    best = None
    for u in fits(ta, gaps, s - NEAR, s + NEAR):
        for v in fits(tb, gaps, s + shift - NEAR, s + shift + NEAR):
            d = (v - u - shift) * 1000
            if best is None or d.std(ddof=1) < best[0]:
                best = (d.std(ddof=1), float(np.median(d)), len(d))
    return best


def w01_opening(q):
    """W01 opening rule on gaps one to eight, as in experiments/w01-watkins-gap/sep.py."""
    if min(q) < .015 - 1e-8 or max(q[:2]) > .23 + 1e-7:
        return False
    k = 1 if q[1] > q[0] else 0
    return .030 <= median(q[k + 1:k + 7] if q[k] >= .1 - 1e-10 else q[:6]) <= .060


def openings(a, b):
    """[(start, delay ms, clean)] of eligible nine-click openings from one delay-defined source."""
    lo, hi = np.searchsorted(b, a - MAXD), np.searchsorted(b, a + MAXD)
    i = np.repeat(np.arange(len(a)), hi - lo)
    d = b[np.concatenate([np.arange(x, y) for x, y in zip(lo, hi)])] - a[i]
    left, right = np.searchsorted(a[i], a[i] - WIN), np.searchsorted(a[i], a[i] + WIN, side='right')
    best = {}
    for k in range(len(i)):
        near = slice(left[k], right[k])
        sup = len(np.unique(i[near][np.abs(d[near] - d[k]) <= TOL])) - 1
        if sup >= 2 and sup > best.get(i[k], (0, 0))[0]:
            best[i[k]] = (sup, d[k])
    tracks, lab = [], np.full(len(a), -1)
    for c in sorted(best):
        hit = min(((abs(np.median(x['d'][-7:]) - best[c][1]), j) for j, x in enumerate(tracks)
                   if a[c] - x['t'][-1] <= ACTIVE), default=(1, 0))
        if hit[0] > 2 * TOL:
            tracks.append({'t': [], 'd': []})
            hit = (0, len(tracks) - 1)
        lab[c] = hit[1]
        tracks[hit[1]]['t'].append(a[c])
        tracks[hit[1]]['d'].append(best[c][1])
    out = []
    for j, x in enumerate(tracks):
        t, dd = np.array(x['t']), np.array(x['d'])
        for seg in np.split(np.arange(len(t)), np.where(np.diff(t) >= SIL)[0] + 1):
            if len(seg) >= 9 and w01_opening(list(np.diff(t[seg[:9]]))):
                s, e = t[seg[0]], t[seg[8]]
                other = lab[(a >= s - .005) & (a <= e + .005)]
                out.append((s, 1000 * np.median(dd[seg[:9]]), not np.any((other >= 0) & (other != j))))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    for x in ('peaks', 'vachon', 'anchors', 'out'):
        ap.add_argument('--' + x, required=True)
    a = ap.parse_args()
    start = {r['coda']: (r['tape'], float(r['start_s'])) for r in csv.DictReader(open(a.anchors))}
    gaps = s28v_gaps(a.vachon, start)
    pk = {t: [peaks(a.peaks, c) for c in ch] for t, ch in CH.items()}
    rows = []
    print('1. Codas: SD of the delay over the clicks of one coda; control = second channel read 20 s later')
    for t, ch in CH.items():
        cod = sorted((s, k) for k, (tape, s) in start.items() if tape == t)
        for x, y in [(i, j) for i in range(len(ch)) for j in range(i + 1, len(ch))]:
            got = [(s, k, coda_delay(pk[t][x][0], pk[t][y][0], gaps[k], s)) for s, k in cod]
            ctl = [coda_delay(pk[t][x][0], pk[t][y][0], gaps[k], s, 20.0) for s, k in cod]
            got = [g for g in got if g[2]]
            rows += [(t, ch[x], ch[y], k, f'{s:.3f}', g[2], f'{g[1]:.2f}', f'{g[0]:.3f}') for s, k, g in got]
            if got:
                sd, md = np.array([g[2][0] for g in got]), np.array([g[2][1] for g in got])
                print(f'  {t} {ch[x][5:]}-{ch[y][5:]}: codas {len(cod)}, on both {len(got)}, SD median {np.median(sd):.3f} ms, '
                      f'SD <= 0.3 ms {np.sum(sd <= .3)} (control {sum(1 for c in ctl if c and c[0] <= .3)}), '
                      f'delays {md.min():.1f} to {md.max():.1f} ms')
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('tape channel_a channel_b coda start_s clicks delay_ms sd_ms'.split())
        w.writerows(rows)
    print('2. Neighbouring codas, first pair of each tape, SD <= 0.3 ms: delays within 1 ms')
    tot = np.zeros(4, int)
    for t, ch in CH.items():
        x, y = (2, 3) if t in ('90033', '90039') else (0, 1)
        q = sorted((float(r[4]), float(r[6])) for r in rows if r[:3] == (t, ch[x], ch[y]) and float(r[7]) <= .3)
        n = [abs(v[1] - u[1]) <= 1 for u, v in zip(q, q[1:]) if v[0] - u[0] <= 10]
        f = [abs(v[1] - u[1]) <= 1 for i, u in enumerate(q) for v in q[i + 1:] if v[0] - u[0] > 60]
        tot += [sum(n), len(n), sum(f), len(f)]
        print(f'  {t} {ch[x][5:]}-{ch[y][5:]}: next coda within 10 s {sum(n)}/{len(n)}, codas more than 60 s apart {sum(f)}/{len(f)}')
    print(f'  all: {tot[0]}/{tot[1]} and {tot[2]}/{tot[3]}')
    print('3. Nine-click W01 openings per tape and pair; control = second channel shifted by 0.7, -0.9, 1.7, -2.3 s')
    keep = {}
    for t, ch in CH.items():
        for x, y in ((0, 1), (2, 3))[:len(ch) // 2]:
            p, q = pk[t][x][0], pk[t][y][0]
            o = keep[t, x] = openings(p, q)
            c = [len(openings(p, np.sort(q + s))) for s in (.7, -.9, 1.7, -2.3)]
            print(f'  {t} {ch[x][5:]}-{ch[y][5:]}: {pk[t][x][1] / 60:.1f} min, eligible {len(o)}, clean {sum(z[2] for z in o)}, control eligible {np.mean(c):.2f}')
    q = [(float(r[4]), float(r[6]) / 1000) for r in rows if r[:3] == ('90040', '90040CH1', '90040CH3') and float(r[7]) <= .4]
    fit = np.polyfit(*zip(*q), 2)
    tb = np.array([z[0] for z in keep['90040', 2]])
    both = [sum(np.any(np.abs(tb - z[0] - s - np.polyval(fit, z[0])) <= .12) for z in keep['90040', 0])
            for s in (0, -9, -7, -5, -3, 3, 5, 7, 9)]
    print(f'  90040: {both[0]} of {len(keep["90040", 0])} openings of CH1-CH2 are also found by CH3-CH4 alone; shifted {np.mean(both[1:]):.2f}')


if __name__ == '__main__':
    main()
