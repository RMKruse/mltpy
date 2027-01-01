"""Where does score() on new data fail? Reproduce the InfeasibleParameterError."""
from p06_common import *
from mltpy import InfeasibleParameterError
rng = np.random.default_rng(0)
x0, y0 = dgp(5000, rng); truth = fit("interaction", y0, x0)
fails = {k: 0 for k in ("interaction", "shift", "marginal")}; shown = 0; R = 300; n = 300
for r in range(R):
    x = rng.uniform(size=n); y = truth.simulate(n, x, random_state=rng)
    xt = rng.uniform(size=n); yt = truth.simulate(n, xt, random_state=rng)
    for k in fails:
        m = fit(k, y, x, order=8 if k == "marginal" else 5)
        try: m.score(yt, xarg(k, xt))
        except InfeasibleParameterError as e:
            fails[k] += 1
            if shown < 3:
                shown += 1
                tr = m.predict(yt, xarg(k, xt), what="trafo")
                T = m.theta_ if k != "interaction" else m.Theta_
                ok = []
                for q in range(n):
                    try: ok.append(np.isfinite(m.score(yt[q:q+1], None if k == "marginal" else xarg(k, xt)[q:q+1])))
                    except InfeasibleParameterError as e2: ok.append(False); msg = str(e2)[:60]
                bad = ~np.array(ok)
                print(k, "rep", r, "| bad test rows", bad.sum(), "y =", yt[bad], "x =", xt[bad], "| train range", y.min().round(3), y.max().round(3),
                      "| min coefficient step", np.diff(T, axis=0).min(), "| converged", m.result_.converged, "|", msg)
print("score() raised on new data in", fails, "of", R)
