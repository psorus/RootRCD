"""SWaT.A1 (Dec 2015) root-cause samples from the TSB-AD-M copy + the official attack list.

Data: TSB-AD-M 172_SWaT_id_2 (399,919 x 51, original sensor names, 1 s ticks, last column = attack label). It is the
A1 attack file (SWaT_Dataset_Attack_v0, 449,919 rows from 2015-12-28 10:00:00) without its first 50,000 rows, i.e.
tick i = 2015-12-28 23:53:20 + i s. The offset is not assumed blindly: it is re-estimated as the shift that best
aligns the listed attack intervals with the TSB label (search over +-1 day), and per attack the label coverage of
[start, end] is logged.
Root causes: List_of_attacks_Final.xlsx (official iTrust attack list, as shipped in hanxiao0607/AERCA
datasets/swat): Start Time, End Time (time of day, same date as start), Attack Point. "2015-01-02" dates are the known
typo for 2016-01-02 (checked by the alignment). Attack points are mapped to columns by removing '-'
(LIT-101 -> LIT101); an attack is dropped if any attack point is not a measured column or if it lies outside the file.
Samples: the series is cut on the FIXED grid of 5000-tick blocks (the model's own windows, no shift around the event);
the blocks overlapping an attack are one sample, attacks sharing blocks are merged into one sample (all their attack
points are roots), so every attack is scored once. Selecting which blocks to score uses the labels (like the CATS
5000-blocks) -> oracle_event_window=True at block granularity. root = attack-point channel over [start, end],
anom = root (no affected-channel labels).

    PYTHONPATH=<openpyxl dir> python adapters/adapt_swat.py <TSB-AD-M dir> <attack list xlsx> <out dir>
"""
import glob, json, sys
import numpy as np
import pandas as pd

BLOCK = 5000
ORIGIN = pd.Timestamp("2015-12-28 10:00:00")
DROPPED_ROWS = 50000


def main(tsb, xlsx, out):
    f = glob.glob(f"{tsb}/172_SWaT_id_2_*.csv")[0]
    df = pd.read_csv(f)
    cols = [c.strip() for c in df.columns[:-1]]
    X = df.iloc[:, :-1].to_numpy(np.float32); lab = df.iloc[:, -1].to_numpy() > 0
    T = len(X)
    L = pd.read_excel(xlsx, header=0, index_col=0)
    L = L[pd.to_datetime(L["Start Time"], errors="coerce").notna() & L["End Time"].notna()].copy()
    ev = []
    for aid, r in L.iterrows():
        s = pd.Timestamp(r["Start Time"])
        if s.year == 2015 and s.month == 1:
            s = s.replace(year=2016)
        e = pd.Timestamp(f"{s.date()} {r['End Time']}")
        ev.append(dict(attack=int(aid), start=s, end=e, points=[p.strip() for p in str(r["Attack Point"]).split(",")],
                       actual_change=str(r.get("Actual Change", ""))))
    # offset check: shift (s) maximizing label coverage of the listed intervals
    t0_nom = ORIGIN + pd.Timedelta(seconds=DROPPED_ROWS)

    def coverage(t0):
        c = []
        for e in ev:
            a, b = int((e["start"] - t0).total_seconds()), int((e["end"] - t0).total_seconds())
            if 0 <= a and b < T:
                c.append(lab[a:b + 1].mean())
        return np.sum(c), len(c)
    shifts = list(range(-86400, 86401, 60)) + list(range(-120, 121))
    best = max(shifts, key=lambda d: coverage(t0_nom + pd.Timedelta(seconds=d))[0])
    print(f"nominal start {t0_nom}, best shift {best} s, coverage nominal {coverage(t0_nom)}, best {coverage(t0_nom + pd.Timedelta(seconds=best))}")
    assert best == 0 or coverage(t0_nom + pd.Timedelta(seconds=best))[0] - coverage(t0_nom)[0] < 0.5, "offset mismatch"
    audit = dict(file=f.split("/")[-1], t0=str(t0_nom), shift_best=best, events=[], dropped={})
    keep = []
    for e in ev:
        a, b = int((e["start"] - t0_nom).total_seconds()), int((e["end"] - t0_nom).total_seconds())
        pts = [p.replace("-", "") for p in e["points"]]
        rec = dict(attack=e["attack"], start=str(e["start"]), end=str(e["end"]), points=e["points"], tick_start=a, tick_end=b)
        if a < 0 or b >= T:
            audit["dropped"].setdefault("outside the TSB-AD file (first 50,000 rows removed there)", []).append(e["attack"]); continue
        if any(p not in cols for p in pts):
            audit["dropped"].setdefault("attack point not a measured column", []).append(e["attack"]); continue
        rec["label_coverage"] = float(lab[a:b + 1].mean())
        rec["cols"] = [cols.index(p) for p in pts]
        audit["events"].append(rec); keep.append(rec)
    # group attacks by shared 5000-blocks
    groups = []
    for r in sorted(keep, key=lambda r: r["tick_start"]):
        b0, b1 = r["tick_start"] // BLOCK, r["tick_end"] // BLOCK
        if groups and b0 <= groups[-1]["b1"]:
            groups[-1]["b1"] = max(groups[-1]["b1"], b1); groups[-1]["ev"].append(r)
        else:
            groups.append(dict(b0=b0, b1=b1, ev=[r]))
    data = {}
    for g in groups:
        s, e = g["b0"] * BLOCK, min(T, (g["b1"] + 1) * BLOCK)
        root = np.zeros((e - s, len(cols)), bool)
        for r in g["ev"]:
            root[r["tick_start"] - s:r["tick_end"] - s + 1, r["cols"]] = True
        name = "swat_" + "_".join(f"a{r['attack']}" for r in g["ev"])
        data[name] = dict(x=X[s:e], root=root, label=lab[s:e], start=s)
        g["name"] = name
    np.savez_compressed(f"{out}/swat_a1.npz", names=np.array(list(data)), cols=np.array(cols),
                        **{f"{k}__{n}": v for n, d in data.items() for k, v in d.items()})
    audit["samples"] = [dict(name=g["name"], start=g["b0"] * BLOCK, blocks=g["b1"] - g["b0"] + 1,
                             attacks=[r["attack"] for r in g["ev"]]) for g in groups]
    audit["oracle_event_window"] = "block-level (fixed 5000 grid, blocks chosen because they contain an attack)"
    json.dump(audit, open(f"{out}/swat_audit.json", "w"), indent=1, default=str)
    print(f"{len(ev)} listed attacks with times, {len(keep)} kept, dropped { {k: v for k, v in audit['dropped'].items()} }")
    print(f"{len(groups)} samples, label coverage per attack: " + ", ".join(f"{r['attack']}:{r['label_coverage']:.2f}" for r in keep))
    print("roots:", [(r["attack"], r["points"]) for r in keep])


if __name__ == "__main__":
    main(*sys.argv[1:4])
