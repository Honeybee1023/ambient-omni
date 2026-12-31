#!/usr/bin/env python3
"""Coarse-to-fine snapshot scoring that keeps the selection rule unchanged: the reported snapshot is the lowest-FID one
among ALL saved snapshots in a window (<= T, and <= 1.8T for the long Ambient-o runs). Scored first: every `coarse`
kimg. Then, repeatedly, the unscored neighbours (+-step) of every scored snapshot within `margin` of the window's best
(margin = max(abs, rel * best)), until none remain. Every snapshot left unscored then lies between two scored
neighbours that are both worse than best + margin. The remaining snapshots can be scored later to verify.
plan(scored, available, windows) -> next kimgs to score (coarse first)."""
def plan(scored, available, windows, coarse=1024, step=512, m_abs=0.15, m_rel=0.03):
    avail = set(available); out = []
    for W in windows:
        inw = [k for k in available if 0 < k <= W]
        c = [k for k in inw if (k % coarse == 0 or k == W) and k not in scored]
        if c: out += c; continue
        sw = {k: v for k, v in scored.items() if 0 < k <= W}
        if not sw: continue
        best = min(sw.values()); thr = best + max(m_abs, m_rel * best)
        for k, v in sw.items():
            if v <= thr:
                for nb in (k - step, k + step):
                    if nb in avail and 0 < nb <= W and nb not in scored: out.append(nb)
    seen = set(); res = []
    for k in out:
        if k not in seen: seen.add(k); res.append(k)
    return res

if __name__ == '__main__':
    import argparse, glob, json, os, re
    a = argparse.ArgumentParser()
    a.add_argument('--out', required=True); a.add_argument('--rundir', required=True)
    a.add_argument('--key', required=True); a.add_argument('--windows', required=True)
    a.add_argument('--coarse', type=int, default=1024); a.add_argument('--step', type=int, default=512)
    o = a.parse_args()
    avail = sorted(int(re.search(r'snapshot-0*(\d+)\.pkl', f).group(1)) for f in glob.glob(f'{o.rundir}/network-snapshot-*.pkl') if re.search(r'snapshot-0*(\d+)\.pkl', f))
    scored = {}
    for f in glob.glob(f'{o.out}/k[0-9]*.json'):
        if re.fullmatch(r'k\d{6}\.json', os.path.basename(f)):
            d = json.load(open(f));
            if o.key in d: scored[int(d['kimg'])] = float(d[o.key])
    print(' '.join(str(k) for k in plan(scored, avail, [int(x) for x in o.windows.split(',')], o.coarse, o.step)))
