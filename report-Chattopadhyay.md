# Randomly Localized Conformal Prediction in Python

**STAT 607 Final Project · Srijan Chattopadhyay · Fall 2026**

## 1. Motivation

A regression prediction interval should reflect how uncertain the response is at a new feature value. With absolute residual scores, standard split conformal prediction uses one residual cutoff for every test point. A common width can be too wide where the response is predictable and too narrow where it is noisy, even when overall coverage meets the target. Randomly localized conformal prediction (RLCP) gives more weight to calibration observations near a randomly drawn center so interval widths can adapt to the features.

I implemented the ordinary and smoothed variants of Hore and Barber’s RLCP in NumPy. The goal was to make the methods usable with a separately fitted Python regression model and to test whether reusing computations could speed up the smoothed method. Researchers and students working with heteroskedastic regression data can use the implementation to construct and evaluate adaptive prediction intervals. [Hore and Barber (2025)](https://doi.org/10.1093/jrsssb/qkae103)

## 2. Project Description

Given a fitted predictor $\hat\mu$, compute calibration scores $R_i=|Y_i-\hat\mu(X_i)|$. For a test feature vector $x_*$, draw a center $Z$ near $x_*$, then normalize the kernel weights of the calibration points and the test point at that center. The bandwidth controls both the spread of the center draw and the locality of the weights.

- **Ordinary RLCP.** Take the weighted $(1-\alpha)$-quantile $q$ of the calibration scores with an additional score of $+\infty$ carrying the test point’s weight $w_*$. Return $[\hat\mu(x_*)-q,\hat\mu(x_*)+q]$. The Python implementation uses a Gaussian kernel.
- **Smoothed RLCP.** Draw one independent $U\sim\operatorname{Uniform}(0,1)$ per test point. For a candidate response $y$, let $r=|y-\hat\mu(x_*)|$. Accept $y$ when
  $p_{\mathrm{sm}}(y)=\sum_{i:R_i>r}w_i+U\bigl(w_*+\sum_{i:R_i=r}w_i\bigr)>\alpha$.
  The same $U$ applies to all candidates for that test point. The implementation returns the score cutoff and whether it is included, and supports Gaussian and uniform-ball (box) kernels.

**STAT 607 techniques.** I used NumPy broadcasting and rowwise vectorized distance calculations. For Gaussian weights, I subtracted the largest log-weight before exponentiating. The common rescaling leaves relative weights intact and keeps the largest rescaled weight at one. I sorted scores and identified ties once, then reused that order for every test point. With $n$ calibration scores and $m$ distinct values, grouping the new weights takes $O(n)$ per test point. A reverse cumulative sum computes all the tail masses in $O(m)$, compared with $O(m^2)$ work to recompute each tail separately. Unit tests and benchmarks with shared random inputs checked the implementation.

## 3. Results and Demonstration

**Prediction intervals.** In one seeded simulation, I fitted a line on 500 training observations, calibrated on 1,000 held-out observations, and evaluated both Gaussian methods on 4,000 test points. The noise standard deviation was 0.3 for $X<0$ and 1.5 for $X\ge 0$. Both methods used bandwidth 0.25 and a 90% nominal coverage target.

| Region | Ordinary coverage | Ordinary mean width | Smoothed coverage | Smoothed mean width |
|---|---:|---:|---:|---:|
| Low noise | 90.8% | 1.357 | 90.5% | 1.344 |
| High noise | 90.0% | 5.033 | 89.6% | 4.975 |
| Overall | 90.3% | 3.254 | 90.0% | 3.218 |

Mean interval width increased from about 1.35 to about 5.0 in the high-noise region. The regional coverage numbers describe this simulation.

**Runtime and agreement.** I compared smoothed box-kernel RLCP with the authors’ R workflow on the same 500 test points per configuration, sharing the simulated data, random centers, and smoothing draws. The benchmark checked that cutoffs agreed within numerical tolerance and coverage decisions matched exactly in all six configurations. Each time is the median of three runs on my Mac. The timings include calibration preparation, cutoff calculation, and coverage evaluation. [Authors’ R implementation](https://github.com/rohanhore/RLCP)

| Calibration size | Authors’ R (ms) | Python (ms) | R time / Python time |
|---:|---:|---:|---:|
| 100 | 273 | 10.03 | 27.2× |
| 300 | 646 | 11.13 | 58.0× |
| 800 | 1,373 | 12.72 | 108.0× |
| 1,000 | 1,609 | 13.24 | 121.5× |
| 2,000 | 2,820 | 15.60 | 180.8× |
| 3,000 | 4,007 | 16.90 | 237.1× |

The observed speedup includes differences in both implementation and runtime. The comparison covers smoothed box-kernel RLCP.

The project includes a seeded simulation in `demo.py`, five unit tests, and a cross-language comparison in `benchmark_upstream.py`.

## 4. Lessons Learned

The main implementation challenge was handling ties correctly. In smoothed RLCP, treating a score equal to the cutoff as automatically covered can change the result. Returning both the cutoff and an endpoint-inclusion flag made the acceptance rule explicit and testable.

The course changed how I approached optimization. I looked for quantities that could be computed once and reused across predictions, and for overlapping sums that could share intermediate results. Sharing random draws across languages also made it possible to check individual predictions before interpreting speed differences. Comparing only aggregate coverage would have hidden disagreements on individual test points.
