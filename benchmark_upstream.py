"""Benchmark ordinary Gaussian RLCP and smoothed box RLCP against R."""
import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from statistics import median

import numpy as np

from src import GaussianRLCP, SmoothedRLCP

# This adapter pins random draws. The upstream RLCP and quantile bodies
# are loaded intact, including the original distance/weight computation.
R_DRIVER = """
args <- commandArgs(TRUE)
upstream <- new.env()
sys.source(args[1], upstream)
d <- as.matrix(read.csv(args[2], na.strings=c("NA", "nan")))
n <- sum(is.na(d[, 3]))
cal <- d[seq_len(n), , drop=FALSE]
test <- d[-seq_len(n), , drop=FALSE]
upstream$runifball <- function(n, center, radius) {
    state$i <- state$i + 1L
    matrix(test[state$i, 3], nrow=1)
}
upstream$runif <- function(n, min=0, max=1) test[state$i, 4]
state <- new.env()
run <- function() {
    state$i <- 0L
    upstream$RLCP(cal[, 1, drop=FALSE], cal[, 2], test[, 1, drop=FALSE],
                  test[, 2], "box", 0.18, 0.1)
}
if (args[5] == "ordinary") {
    # Direct R implementation of the weighted quantile in the paper.
    # Column 3 contains the standardized Gaussian center draw in this mode.
    run <- function() {
        ord <- order(cal[, 2])
        scores <- c(cal[ord, 2], Inf)
        features <- cal[ord, 1]
        cutoff <- numeric(nrow(test))
        for (i in seq_len(nrow(test))) {
            noise <- test[i, 3]
            offsets <- (features - test[i, 1]) / 0.18 - noise
            logw <- -0.5 * c(offsets^2, noise^2)
            cumulative <- cumsum(exp(logw - max(logw)))
            k <- which(cumulative >= 0.9 * tail(cumulative, 1))[1]
            cutoff[i] <- scores[k]
        }
        cbind(as.integer(test[, 2] <= cutoff), cutoff)
    }
}
times <- replicate(3, system.time(result <- run())[["elapsed"]])
result <- run()
write.csv(result, args[3], row.names=FALSE)
writeLines(as.character(median(times)), args[4])
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="Path to the cloned authors' repository")
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--output", type=Path, default=Path("rlcp_comparison.csv"))
    args = parser.parse_args()
    source = (args.upstream / "utils/methods.R").resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    print(f"Upstream commit {commit}")
    results = []
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        driver, data, output, timing = [folder / name for name in
                                        ("driver.R", "data.csv", "output.csv", "timing.txt")]
        driver.write_text(R_DRIVER)
        for n_cal in (100, 300, 800, 1000, 2000, 3000):
            rng = np.random.default_rng(607 + n_cal)
            n_test = 500
            x = rng.random(n_cal + n_test)
            scores = np.round(np.abs(rng.normal(scale=np.where(x < .5, .3, 1.5))), 2)
            centers = x[n_cal:] + rng.uniform(-.18, .18, n_test)
            uniforms = rng.random(n_test)
            center_seed = 10607 + n_cal
            noise = np.random.default_rng(center_seed).standard_normal(n_test)
            zero_cal = np.zeros(n_cal)
            zero_test = np.zeros(n_test)
            for method, kernel, reference, shared_draws in [
                ("ordinary", "gaussian", "direct R reference", noise),
                ("smoothed", "box", "authors R workflow", centers),
            ]:
                columns = np.column_stack((x, scores, np.r_[np.full(n_cal, np.nan), shared_draws],
                                           np.r_[np.full(n_cal, np.nan), uniforms]))
                # R Benchmark inputs are round-tripped at full double precision.
                np.savetxt(data, columns, delimiter=",", header="x,score,draw,u", comments="")
                subprocess.run([args.rscript, str(driver), str(source), str(data),
                                str(output), str(timing), method], check=True)
                r_result = np.loadtxt(output, delimiter=",", skiprows=1)
                times = []
                for _ in range(3):
                    start = perf_counter()
                    if method == "ordinary":
                        model = GaussianRLCP(x[:n_cal], scores[:n_cal], zero_cal, bandwidth=.18)
                        limits = model.predict_interval(x[n_cal:], zero_test, seed=center_seed)
                        cutoffs = limits[:, 1]
                        covered = scores[n_cal:] <= cutoffs
                    else:
                        model = SmoothedRLCP(x[:n_cal], scores[:n_cal], bandwidth=.18, kernel="box")
                        cutoffs, closed = model.thresholds(
                            x[n_cal:], centers=centers, uniforms=uniforms)
                        test_scores = scores[n_cal:]
                        covered = (test_scores < cutoffs) | (closed & (test_scores == cutoffs))
                    times.append(perf_counter() - start)
                np.testing.assert_array_equal(covered, r_result[:, 0])
                np.testing.assert_allclose(cutoffs, r_result[:, 1], rtol=0, atol=1e-14)
                r_s = float(timing.read_text())
                py_s = median(times)
                results.append(dict(method=method, kernel=kernel, r_reference=reference, n_cal=n_cal, n_test=n_test, r_seconds=r_s, python_seconds=py_s,
                                    ratio=r_s / py_s))
                print(results[-1])
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
