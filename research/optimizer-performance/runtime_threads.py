"""Observe active CPU threads under the campaign's unchanged environment."""

import os
import subprocess
import sys
import time

import campaign as C
import psutil


def main():
    assert all(os.environ.get(k) == "1" for k in C.THREADS)
    python = """
import ctypes, json, time
import numpy as np
lib=ctypes.CDLL('/System/Library/Frameworks/Accelerate.framework/Accelerate')
query=lib.BLASGetThreading
query.restype=ctypes.c_uint
mode=query()
assert mode in (0,1)
a=np.ones((1000,1000),dtype=np.float64)
start=time.monotonic(); n=0
while time.monotonic()-start<4:
    z=a@a; n+=1
assert z[0,0]==1000 and n>0
print(json.dumps(dict(blas_threading_mode=mode,gemm_calls=n)))
"""
    r = """
a<-matrix(1,1000,1000);t<-proc.time()[["elapsed"]];n<-0
while(proc.time()[["elapsed"]]-t<4){z<-crossprod(a);n<-n+1}
stopifnot(z[1,1]==1000,n>0)
cat("crossprod calls",n,"BLAS",extSoftVersion()[["BLAS"]],"\\n")
"""
    results = []
    for name, command in (
        ("Python/NumPy", [sys.executable, "-c", python]),
        ("R", ["Rscript", "-e", r]),
    ):
        started = time.monotonic()
        child = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        previous = {}
        observations = []
        error = None
        try:
            while child.poll() is None:
                current = {
                    x.id: x.user_time + x.system_time
                    for x in psutil.Process(child.pid).threads()
                }
                deltas = {k: v - previous.get(k, v) for k, v in current.items()}
                observations.append(
                    dict(
                        time_s=time.monotonic() - started,
                        threads=len(current),
                        active_over_10ms=sum(v > 0.01 for v in deltas.values()),
                        cpu_s=sum(max(0, v) for v in deltas.values()),
                    )
                )
                previous = current
                if time.monotonic() - started > 12:
                    child.kill()
                    raise RuntimeError("thread probe timeout")
                time.sleep(0.2)
        except psutil.Error as exc:
            error = repr(exc)
        finally:
            stdout, stderr = child.communicate(timeout=15)
        results.append(
            dict(
                runtime=name,
                exit_code=child.returncode,
                stdout=stdout,
                stderr=stderr,
                error=error,
                samples=observations,
                max_active=max(
                    (x["active_over_10ms"] for x in observations), default=0
                ),
            )
        )
    C.write(
        C.HERE / "runtime_threads.json",
        dict(
            environment={k: os.environ[k] for k in C.THREADS},
            results=results,
            meaning=(
                "representative dense BLAS calls; >10ms CPU in a .2s interval; "
                "not a claim about every kernel or idle thread count"
            ),
            header=(
                "installed macOS SDK vecLib thread_api.h: BLASGetThreading "
                "queries per-thread policy, 0=automatic, 1=single"
            ),
            single_active_thread_observed=all(x["max_active"] == 1 for x in results),
        ),
    )
    assert all(x["exit_code"] == 0 for x in results), results
    print(
        "representative BLAS active CPU threads",
        [(x["runtime"], x["max_active"]) for x in results],
        flush=True,
    )


if __name__ == "__main__":
    main()
