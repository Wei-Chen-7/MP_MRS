"""Run one function for many jobs on all cores. Import this file before numpy and jax."""
import csv
import os
from pathlib import Path

# One thread per process, or the processes get in each other's way. NPROC is for jax.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NPROC"] = "1"
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context


def workers():
    """One process per core. If one of them dies (no memory left), we get an error and not silence."""
    return ProcessPoolExecutor(mp_context=get_context("spawn"))


def run(function, jobs):
    """The results of function(job) for all jobs, in the same order."""
    with workers() as pool:
        return list(pool.map(function, jobs))


def run_and_save(function, jobs, path, header):
    """For long runs: every result, a list, goes into the table at once, in the order of the jobs.
    The unfinished table is called <path>.part. If the run is stopped, the next one goes on there."""
    part = Path(f"{path}.part")
    if not part.exists():
        part.write_text(",".join(header) + "\n")
    done = len(part.read_text().splitlines()) - 1
    with open(part, "a", newline="") as file, workers() as pool:
        writer = csv.writer(file, lineterminator="\n")
        for row in pool.map(function, jobs[done:]):
            writer.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in row])
            file.flush()
    part.rename(path)
