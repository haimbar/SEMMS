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

# ---- initNN, inits and lockedOut are reported in terms of the original Z -----------------

check_outputs <- function(fit, dat, info = "") {
  K <- dat$K
  nn <- fit$gam.out$nn
  lo <- fit$gam.out$lockedOut
  expect_true(all(fit$initNN %in% seq_len(K)), info = info)
  expect_length(fit$inits$beta, K)
  expect_length(fit$inits$discard, K)
  expect_true(all(fit$inits$discard >= -1 & fit$inits$discard < K), info = info)
  expect_length(lo, K)
  expect_true(all(lo[nn] == 0), info = info)                         # selected variables are not locked out
  expect_true(all(lo[lo != 0] %in% nn), info = info)                 # pointers are selected variables
  # each locked-out variable points to the selected variable it is most correlated with
  C <- abs(cor(dat$Z))
  for (k in which(lo != 0)) {
    expect_equal(lo[k], nn[which.max(C[k, nn])], info = paste(info, "variable", k))
  }
  # without the edgefinder graph, locked-out means |cor| > mincor with a selected variable
  invisible(NULL)
}

test_that("initNN, inits and lockedOut use the original column numbers (edgefinder on and off)", {
  skip_on_cran()
  dat <- sim_blocks(3)
  for (ef in c(TRUE, FALSE)) {
    set.seed(1)
    fit <- fitSEMMS(dat, distribution = "N", nn = 3, mincor = 0.7, initWithEdgeFinder = ef)
    check_outputs(fit, dat, info = paste("edgefinder =", ef))
  }
})

test_that("lockedOut identifies the correlated block members of each selected variable", {
  skip_on_cran()
  dat <- sim_blocks(3)   # blocks of 5 predictors with within-block correlation 0.9
  set.seed(1)
  fit <- fitSEMMS(dat, distribution = "N", nn = 3, mincor = 0.7, initWithEdgeFinder = FALSE)
  nn <- fit$gam.out$nn; lo <- fit$gam.out$lockedOut
  block <- function(j) ifelse(j <= 150, ceiling(j / 5), NA)
  tied <- which(lo != 0)
  expect_true(length(tied) > 0)
  # a variable locked out in favour of a selected one belongs to the same block
  expect_true(all(block(tied) == block(lo[tied])))
  # and every other member of a selected variable's block is accounted for
  for (j in nn[nn <= 150]) {
    others <- setdiff(((block(j) - 1) * 5 + 1):(block(j) * 5), j)
    expect_true(all(others %in% c(tied, nn)))
  }
})

test_that(".semms_lockedout handles edge cases", {
  Z <- scale(matrix(rnorm(60 * 4), 60, 4)); Z[, 2] <- Z[, 1] + 0.01 * rnorm(60)
  expect_equal(SEMMS:::.semms_lockedout(Z, integer(0), 0.7), integer(4))
  expect_equal(SEMMS:::.semms_lockedout(Z, 1:4, 0.7), integer(4))
  expect_equal(SEMMS:::.semms_lockedout(Z, 1, 0.7), c(0L, 1L, 0L, 0L))
})
