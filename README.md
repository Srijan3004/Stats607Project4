# Gaussian RLCP for regression

An independent NumPy implementation of the Gaussian-kernel split regression version of [Hore and Barber's randomly localized conformal prediction](https://doi.org/10.1093/jrsssb/qkae103). [Authors' research code](https://github.com/rohanhore/RLCP).

## Quick start

With Python 3.9 or newer, run from the extracted folder:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py
```

For a separately fitted regression model:

```python
from rlcp_regression import GaussianRLCP

cal = GaussianRLCP(X_cal, y_cal, model.predict(X_cal), bandwidth=0.5)
limits = cal.predict_interval(X_test, model.predict(X_test), alpha=0.1, seed=607)
lower, upper = limits.T
```

Rows are observations. A one-dimensional feature array represents multiple observations of one feature. Supply model predictions as one-dimensional vectors. Choose a bandwidth in feature units and fix it independently of calibration responses. If standardizing features, use the training-set transformation throughout.

## Calculation

Calibration sorts absolute residuals once. For each test observation, the algorithm independently draws a Gaussian center around that observation, weights the sorted calibration residuals by proximity to the center, and assigns the test observation's own weight to an additional score of positive infinity. The first score whose cumulative weight reaches the target gives the interval radius. Sparse neighborhoods can legitimately produce infinite intervals. Prediction processes one test point at a time and reuses the residual order across points. The seed controls center randomization.

## Demonstration

The demo fits a line on training data, calibrates on held-out observations, then reports empirical coverage and average width in low- and high-noise regions of fresh test data. The demo compares Gaussian RLCP and smoothed Gaussian RLCP at the same nominal level and bandwidth. Regional coverage in a single run is descriptive. The paper establishes marginal validity under exchangeability and gives additional local results under its stated conditions.

## Smoothed RLCP and upstream benchmark

`SmoothedRLCP` implements the smoothing rule used in the authors' experiments.
It accepts calibration scores directly and supports Gaussian and uniform-ball
localization. For absolute residual scores, convert each finite score cutoff
to a prediction interval around the model prediction. Use the returned Boolean
to determine whether each finite endpoint is included. A negative infinite
cutoff gives an empty set. A positive infinite cutoff accepts all finite scores.

```python
from rlcp_regression import SmoothedRLCP

model = SmoothedRLCP(X_cal, abs(y_cal - pred_cal), bandwidth=0.18, kernel="box")
cutoff, closed = model.thresholds(X_test, alpha=0.1, seed=607)
```

The benchmark compares the Python package with the authors' original smoothed
box-kernel R workflow. It fixes the centers and smoothing uniforms so both
methods use the same random inputs. It checks score cutoffs and coverage
indicators before reporting the median of three calls. Times include
calibration preparation, predictions, and coverage calculation. They exclude
data generation, file transfer, process startup, and random draws.

With Git and R installed, run from this directory:

```sh
python -m pip install -r requirements.txt
git clone https://github.com/rohanhore/RLCP.git
git -C RLCP checkout 89dd18becb1d5120534cbdc92da18487a65fbf95
python benchmark_upstream.py RLCP
python -m unittest -v
```

The included CSV was measured using native Python and WebR. Use native R
and Python on the same machine to reproduce the algorithm comparison under
native runtimes. The observed timing ratio combines differences in the
implementation and runtime. The upstream benchmark covers the box kernel.
