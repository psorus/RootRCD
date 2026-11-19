"""AERCA synthetic RCA data (Han et al., ICLR 2025, git hanxiao0607/AERCA @ c3dd49d) -> RCA samples.

Uses the OFFICIAL generator classes (datasets/{linear,nonlinear,lorenz96,lotka_volterra}.py) unchanged, with every
option at the default of the official args/<name>_args.py (seed, T, num_vars, mul, adtype=non_causal, ...), except:
  * training_size=0, testing_size=N (=200): only the number of generated series,
  * adlength in {1 (paper default), 10}: two anomaly durations, saved as separate datasets.
x = x_ab_list (anomalous arm), root = label_list > 0 (the injected cells = root cause), anom = root.
Nonlinear with adlength 10 crashes in the official code (not patched) -> skipped.
Checks: finite values, x_ab == x_n before the first root tick (paired arms), 2 <= C <= 74, >= 1 root cell.

    PYTHONPATH=<igraph dir> python adapters/gen_aerca.py <AERCA repo dir> <out dir> [N]
"""
import importlib, json, os, sys
import numpy as np

GENS = {  # name -> (module, class, args module)
    "linear": ("datasets.linear", "Linear", "args.linear_args"),
    "nonlinear": ("datasets.nonlinear", "Nonlinear", "args.nonlinear_args"),
    "lorenz96": ("datasets.lorenz96", "Lorenz96", "args.lorenz96_args"),
    "lotka_volterra": ("datasets.lotka_volterra", "LotkaVolterra", "args.lotka_volterra_args"),
}


def default_options(args_mod):
    """parse the official argparse defaults without command-line arguments"""
    m = importlib.import_module(args_mod)
    fn = [getattr(m, f) for f in dir(m) if f.startswith("get") or f.startswith("parse") or f.startswith("create")]
    sys_argv, sys.argv = sys.argv, [sys.argv[0]]
    try:
        p = fn[0]()
        opts = vars(p.parse_args([]) if hasattr(p, "parse_args") else p)
    finally:
        sys.argv = sys_argv
    return opts


def main(src, out, N=200):
    sys.path.insert(0, src)
    os.makedirs(out, exist_ok=True)
    audit = {}
    if os.path.exists(f"{out}/aerca_audit.json"):   # keep earlier entries when only some generators are re-run
        audit = json.load(open(f"{out}/aerca_audit.json"))
    only = os.environ.get("AERCA_ONLY", "").split()
    for name, (mod, cls, args_mod) in GENS.items():
        if only and name not in only:
            continue
        for adlen in (1, 10):
            opts = default_options(args_mod)
            opts.update(training_size=0, testing_size=N, adlength=adlen, data_dir=os.path.join(out, "_unused"))
            klass = getattr(importlib.import_module(mod), [c for c in dir(importlib.import_module(mod)) if c.lower() == cls.lower()][0])
            g = klass(opts)
            try:
                g.generate_example()
            except Exception as e:   # official generator bug (nonlinear.py: temp_label[t_p, feature_p] for adlength > 1)
                audit[f"aerca_{name}_ad{adlen}"] = dict(skipped=f"official generator fails: {type(e).__name__}: {e}")
                print(name, adlen, "SKIPPED", e, flush=True); continue
            d = g.data_dict
            X, Xn, L = (np.asarray(d[k], np.float64) for k in ("x_ab_list", "x_n_list", "label_list"))
            assert X.shape == Xn.shape == L.shape, (X.shape, Xn.shape, L.shape)
            keep, why = [], {}
            for i in range(len(X)):
                r = L[i] > 0
                if not r.any():
                    why.setdefault("no root cell", []).append(i); continue
                if not np.isfinite(X[i]).all():
                    why.setdefault("non-finite", []).append(i); continue
                t0 = np.flatnonzero(r.any(1))[0]
                if not np.allclose(X[i, :t0], Xn[i, :t0]):
                    why.setdefault("arms differ before onset", []).append(i); continue
                keep.append(i)
            T, C = X.shape[1:]
            assert 2 <= C <= 74, C
            ds = f"aerca_{name}_ad{adlen}"
            np.savez_compressed(f"{out}/{ds}.npz", x=X[keep].astype(np.float32), x_n=Xn[keep].astype(np.float32),
                                root=L[keep] > 0, idx=np.array(keep))
            nroot = (L[keep] > 0).any(1).sum(1)
            span = [(lambda t: t[-1] - t[0] + 1)(np.flatnonzero((L[i] > 0).any(1))) for i in keep]
            audit[ds] = dict(options={k: v for k, v in opts.items() if isinstance(v, (int, float, str, type(None)))},
                             N=int(len(X)), kept=len(keep), dropped={k: len(v) for k, v in why.items()}, T=int(T), C=int(C),
                             roots_per_sample=dict(zip(*map(lambda a: a.tolist(), np.unique(nroot, return_counts=True)))),
                             multi_root_frac=float((nroot > 1).mean()), root_ticks_median=float(np.median(span)))
            print(ds, {k: v for k, v in audit[ds].items() if k != "options"}, flush=True)
    json.dump(audit, open(f"{out}/aerca_audit.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200)
