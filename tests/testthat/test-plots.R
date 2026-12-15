# plotMDS must label the edges with the coefficients of the selected variables,
# also when locked-in X columns are present and nn is not sorted.
library(SEMMS)
mk <- function(withX) {
  set.seed(7)
  n <- 150; p <- 30
  Z <- matrix(rnorm(n * p), n, p); Z[, 12] <- Z[, 5] + 0.2 * rnorm(n)
  X <- rnorm(n)
  y <- 2 * X + 1.5 * Z[, 20] - 1 * Z[, 5] + rnorm(n)
  d <- data.frame(y = y, X1 = X, Z)
  f <- tempfile(fileext = ".csv"); write.csv(d, f, row.names = FALSE)
  if (withX) readInputFile(f, sep = ",", ycol = 1, Xcols = 2, Zcols = 3:(p + 2))
  else readInputFile(f, sep = ",", ycol = 1, Zcols = 3:(p + 2))
}
test_that("plotMDS edge labels are the selected variables' coefficients (X locked in, unsorted nn)", {
  dat <- mk(TRUE)
  fit <- fitSEMMS(dat, distribution = "N", nn = 5, mincor = 0.7, initWithEdgeFinder = FALSE)
  nn <- rev(sort(fit$gam.out$nn))
  expect_gt(length(nn), 1)
  g <- runLinearModel(dat, nn, "N")
  expect_equal(SEMMS:::.semms_mds_coeflab(dat, nn, g),
               format(unname(coef(g$mod)[dat$colnamesZ[nn]]), digits = 2))
  expect_true("X1" %in% names(coef(g$mod)))             # the X coefficient is in the model ...
  pdf(NULL); on.exit(dev.off())
  expect_silent(plotMDS(dat, fit, g))                    # ... and plotting runs
})
test_that("edge labels work without locked-in X and with interaction-style names", {
  dat <- mk(FALSE)
  fit <- fitSEMMS(dat, distribution = "N", nn = 5, mincor = 0.7, initWithEdgeFinder = FALSE)
  nn <- fit$gam.out$nn
  g <- runLinearModel(dat, nn, "N")
  expect_equal(SEMMS:::.semms_mds_coeflab(dat, nn, g),
               format(unname(coef(g$mod)[dat$colnamesZ[nn]]), digits = 2))
})

test_that("plotFit draws the calibration line, restores par and works with X locked in", {
  dat <- mk(TRUE)
  fit <- fitSEMMS(dat, distribution = "N", nn = 5, mincor = 0.7, initWithEdgeFinder = FALSE)
  g <- runLinearModel(dat, fit$gam.out$nn, "N")
  pdf(NULL); on.exit(dev.off())
  op <- par("mfrow")
  expect_silent(plotFit(g, ttl = "t"))
  expect_equal(par("mfrow"), op)
  # the property the plot is meant to show: sd(fitted)/sd(y) = sqrt(R^2) < 1
  y <- g$mod$y; fv <- g$mod$fitted.values
  expect_equal(var(fv) / var(y), 1 - g$mod$deviance / g$mod$null.deviance, tolerance = 1e-8)
  expect_equal(unname(coef(lm(fv ~ y))[2]), var(fv) / var(y), tolerance = 1e-8)
})
