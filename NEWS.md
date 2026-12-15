# SEMMS 0.4.6

## Changes

* `plotFit()`: the left panel (fitted vs. observed) now uses the same limits on both
  axes and shows, besides the identity line (dashed gray), the calibration line, the
  regression of the fitted values on the observed ones (red). With R^2 < 1 the fitted
  values are less spread out than the observed ones (sd(fitted) = sqrt(R^2) sd(y)), so
  the identity line alone made a correct fit look miscalibrated. `ttl` is now used (as
  the title of the left panel), and the graphics parameters are restored on exit.

# SEMMS 0.4.5

## Bug fixes

* `plotMDS()`: the edge labels were `fittedGLM$mod$coefficients[-1]`, which also
  contains the locked-in `Xcols` terms, so with locked-in covariates the labels
  were the covariate coefficients (and the rest were shifted). The labels are now
  the coefficients of the selected variables, looked up by name and in the order
  of `gam.out$nn`, so they are also right when `nn` is not sorted. Long variable
  names are no longer clipped at the left edge of the plot.

# SEMMS 0.4.4

## Bug fixes

* `fitSEMMSmixed()` and `runMixedModel()`: the locked-in fixed effects (the
  `Xcols` given to `readInputFile()`) were part of the SEMMS step but were left
  out of the `lmer`/`glmer` steps, so the estimated random effects absorbed
  whatever the locked-in covariates explained at the group level, and the
  reported mixed model lacked them. They are now included in the fixed part of
  every `lmer`/`glmer` fit (columns named `X_<name>`). Models without `Xcols`
  are unaffected.

---

# SEMMS 0.4.3

## Changes

* `fitSEMMS()`: `gam.out$lockedOut` now has the meaning that the documentation
  always promised. It is an integer vector with one entry per column of `Z`: 0
  for selected variables and for variables not tied to a selected variable,
  otherwise the column number of the selected variable the variable is most
  highly correlated with (absolute correlation above `mincor` or, with
  edgefinder, adjacent to it in the edgefinder graph). It was a 0/1 flag, and
  with edgefinder it also flagged variables linked to the response in the graph
  but not to any selected variable. It is computed after the fit, identically
  with and without edgefinder, so `which(lockedOut != 0)` still gives the
  locked-out variables. The raw 0/1 flag returned by `GAMupdate()` is
  documented as such.
* `fitSEMMS()`: `initNN`, `inits$beta` and `inits$discard` are now expressed in
  the numbering of the original `Z` also when `initWithEdgeFinder = TRUE`
  (previously `initNN` and `inits$beta` used the reduced matrix, whose size
  differs from that of `inits$discard`). Variables edgefinder removed from the
  search have beta 0 and discard -1.
* Selections are unchanged.

---

# SEMMS 0.4.2

## Bug fixes

* `fitSEMMS(initWithEdgeFinder = TRUE)` (also used by `fitSEMMSmixed()`): the
  starting set built from the variables that edgefinder links to the response
  was expressed as column numbers of the full `Z` matrix, but `Z` had already
  been reduced to the cluster centers and unclustered variables. With many
  correlated predictors this either failed with `subscript out of bounds`, or,
  more often, silently initialized the wrong columns and returned an empty or
  incomplete selection. The starting set is now translated to the reduced
  matrix (a linked variable that is not retained is represented by its cluster
  center), with a fallback to the default initialization if none is left.
* `fitSEMMS`: reducing `Z` to a single column no longer drops it to a vector.
* Results obtained with `initWithEdgeFinder = TRUE` can change. In the ozone
  example of the vignette (`mincor = 0.8`, `nn = 15`, edgefinder on) the
  selected model now has 10 variables (AIC 234.1) instead of 7 (AIC 253.4), and
  contains the previous 7. The vignette's Figure 3 and regression table for this
  example were regenerated. The other vignette examples (edgefinder off, NKI70,
  AR1SIM) are unchanged.

## Tests

* Added a testthat regression test for the edgefinder initialization.

---

# SEMMS 0.4.1

## New features

* `fitSEMMSmixed()` now supports **Poisson** (`distribution = "P"`) and
  **binomial** (`distribution = "B"`) responses in addition to Gaussian.
  The fixed-effects step uses the proper Penalised Quasi-Likelihood (PQL)
  IRLS working response (Breslow & Clayton, 1993):

  - Poisson (log link):    `W* = η̂_fixed + (Y − μ̂) / μ̂`
  - Binomial (logit link): `W* = η̂_fixed + (Y − π̂) / (π̂(1 − π̂))`

  Because `μ̂` and `π̂` are continuous fitted values from `glmer`, the
  working response is continuous at every outer iteration for both families.

* Added `.semms_working_response()` (internal): computes the RE-adjusted
  IRLS working response from a fitted `lmer`/`glmer` object for any of the
  three supported families.

* `.semms_fit_mixed()` (internal): unified `lmer`/`glmer` fitter used
  throughout the alternating loop; dispatches to `lmer` for Gaussian and
  `glmer` (with the appropriate family object) for Poisson/binomial.

## Documentation

* Vignette updated: removed the "Gaussian only" caveat, added description
  of the IRLS working response, added non-Gaussian usage examples, and
  added the Breslow & Clayton (1993) reference.
* `DESCRIPTION` updated to reflect non-Gaussian support.

---

# SEMMS 0.3.0

## Bug fixes

* `fitSEMMS`: `scale()` now correctly returns a vector via `as.vector()`, preventing downstream dimension mismatches.
* `fitSEMMS`: Fixed a parenthesis bug in the `initWithEdgeFinder` branch where `length(which(...) > 0)` was always `TRUE`; corrected to `length(which(...)) > 0`.
* `mds2D`: `sqrt()` of potentially negative eigenvalues now uses `sqrt(abs(...))`, preventing `NaN` coordinates on near-singular distance matrices.
* `readInputFile`: Added an informative error for unrecognized file extensions instead of silently failing.
* `ZMatrix` (C++): The empty-selection case now returns an `N×0` matrix instead of an uninitialized `K×1` matrix.
* `fit_gam` (C++): Added positivity floors (`1e-10`) on `s2e` and `s2r` after EM updates to prevent degenerate variance estimates.
* `GAMupdate` (C++): Posterior probability computation is now guarded against division by zero (`psum == 0`).
* `GAMupdate` (C++): `srand()` is now called once before the main loop instead of being re-seeded on every iteration.
* `GAMupdate` (C++): `exit(1)` on log-file open failure replaced with `Rcpp::stop()` to avoid crashing the R session.

## Performance

* **~38× speedup** on large datasets (N=500, P=1,000): `loglik` and `fit_gam` no longer form N×N matrices.
  - Log-determinant: O(N³) → O(L³) via the matrix determinant lemma, where L is the number of currently-selected variables (L << N).
  - Quadratic forms and traces: O(N²) → O(N·L) via the Woodbury identity.
  - `fit_gam` pre-computes `H`, `ZtZ`, `HtH`, `HtY`, and `HtZG` once per call (fixed across EM iterations).
  - `arma::solve` replaces explicit `inv(A)*b` for improved numerical stability.

## Documentation

* Corrected `mincor` default in `fitSEMMS` documentation (was 0.75, is 0.7).
* Removed incorrect note that `mincor` is ignored when `initWithEdgeFinder = TRUE` — it is always used as the correlation lockout threshold in `GAMupdate`.
* Removed spurious `Z` element from `runLinearModel` return-value documentation.
* Corrected `AR1SIM` dataset `@format` (dimensions were transposed).
* Updated all AR1SIM-based examples to use the full predictor range (`Zcols=2:1001`).

## Code quality

* `initVals` (C++): `mincor` parameter type changed from `float` to `double` for consistency.
* `GAMupdate` (C++): Removed unused variables `p`, `kk` (C++), and `zzz` (in `initVals`).

---

# SEMMS 0.2.0

* Added `initWithEdgeFinder` option: uses the `edgefinder` package to identify highly correlated predictor clusters and select cluster centres as the initial candidate set.
* `plotMDS` now shows variables that are locked out due to high correlation with selected predictors.

---

# SEMMS 0.1.1

* Response and predictors are now scaled automatically.
* Added a warning when no predictors survive the Benjamini-Hochberg adjustment during initialization.
* Removed dependency on the `smacof` package; `mds2D` is now implemented internally.
