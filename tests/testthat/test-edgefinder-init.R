# Regression tests: fitSEMMS(initWithEdgeFinder = TRUE) used to take the response-adjacent
# variables from the edgefinder graph as column numbers of the full Z matrix, although Z had
# already been reduced to the cluster centers and singletons. The indices then pointed to the
# wrong columns (silently returning an empty selection) or beyond the matrix ("subscript out of
# bounds").

sim_blocks <- function(seed, N = 100, B = 30, m = 5, rho = 0.9, nnoise = 50) {
  set.seed(seed)
  Z <- do.call(cbind, lapply(seq_len(B), function(b) {
    f <- rnorm(N)
    sapply(seq_len(m), function(j) sqrt(rho) * f + sqrt(1 - rho) * rnorm(N))
  }))
  Z <- cbind(Z, matrix(rnorm(N * nnoise), N, nnoise))
  y <- Z[, 1] - Z[, 2 * m + 2] + rnorm(N)   # one member of block 1 and one of block 3
  df <- data.frame(y = y, Z)
  f <- tempfile(fileext = ".csv")
  write.csv(df, f, row.names = FALSE)
  readInputFile(f, sep = ",", ycol = 1, Zcols = 2:ncol(df))
}
in_block <- function(j, b, m = 5) j >= (b - 1) * m + 1 && j <= b * m

test_that("edgefinder initialization finds the signal blocks (old code returned nothing)", {
  skip_on_cran()
  for (s in c(3, 4, 5)) {   # seeds for which the pre-fix code returned an empty selection
    dat <- sim_blocks(s)
    set.seed(1)
    fit <- fitSEMMS(dat, distribution = "N", nn = 3, initWithEdgeFinder = TRUE)
    nn <- fit$gam.out$nn
    expect_true(any(sapply(nn, in_block, b = 1)), info = paste("seed", s))
    expect_true(any(sapply(nn, in_block, b = 3)), info = paste("seed", s))
    expect_true(all(nn >= 1 & nn <= dat$K))
  }
})

test_that("edgefinder initialization does not fail with 'subscript out of bounds'", {
  skip_on_cran()
  dat <- sim_blocks(28)   # the pre-fix code raised 'subscript out of bounds'
  set.seed(1)
  expect_error(fit <- fitSEMMS(dat, distribution = "N", nn = 3, initWithEdgeFinder = TRUE), NA)
  expect_true(any(sapply(fit$gam.out$nn, in_block, b = 1)))
  expect_true(any(sapply(fit$gam.out$nn, in_block, b = 3)))
})

test_that("results with and without edgefinder agree on which blocks matter", {
  skip_on_cran()
  dat <- sim_blocks(3)
  set.seed(1); a <- fitSEMMS(dat, distribution = "N", nn = 3, initWithEdgeFinder = TRUE)$gam.out$nn
  set.seed(1); b <- fitSEMMS(dat, distribution = "N", nn = 3, initWithEdgeFinder = FALSE)$gam.out$nn
  blk <- function(v) sort(unique(ceiling(v / 5)[v <= 150]))
  expect_equal(blk(a), blk(b))
})
