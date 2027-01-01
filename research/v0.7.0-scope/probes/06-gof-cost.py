"""Cost of one bootstrap draw of the covariate-aware CvM test, interaction CTM."""
import sys; sys.argv = ["x", "1", "10"]
from p06_common import *
from pathlib import Path
src = Path(__file__).with_name("06-calibration.py").read_text()
exec(src[src.index("def cvm"):src.index("def stat")])
rng = np.random.default_rng(0)
for n in (300, 1000, 2000):
    x, y = dgp(n, rng); m = fit("interaction", y, x)
    t = time.perf_counter(); ys = m.simulate(n, x, random_state=0); mb = fit("interaction", ys, x); t1 = time.perf_counter(); cvm(mb, "interaction", ys, x); t2 = time.perf_counter()
    print(f"n={n}: refit {t1-t:.3f}s, statistic {t2-t1:.3f}s -> 999 draws {999*(t2-t)/60:.1f} min")
