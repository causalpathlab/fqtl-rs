# Reference fits from susieR for tests/susier_reference.rs.
#
#   Rscript tests/data/susier/make_reference.R   (susieR 0.14.2, jsonlite)
#
# Simulates genotypes with LD, covariates that act on both genotypes and
# traits, and four traits (two causal, one null, one causal with missing
# values, fitted on its observed rows); fits each trait with
# susieR's documented covariate recipe (the finemapping vignette's
# remove.covariate.effects, regressing the covariates and an intercept out
# of y and X) and susie() at its defaults. Writes the inputs and every
# fitted quantity to reference.json, numbers at full precision.

suppressPackageStartupMessages({
  library(susieR)
  library(Matrix)
  library(jsonlite)
})
stopifnot(as.character(packageVersion("susieR")) == "0.14.2")
set.seed(20261210)

n <- 300
p <- 60

# haplotypes from an AR(1) latent Gaussian (rho 0.9) thresholded at MAF;
# a confounder `a` (like ancestry) shifts the latent values, so it is
# correlated with the genotypes
a <- rnorm(n)
maf <- runif(p, 0.05, 0.5)
haplotype <- function() {
  h <- matrix(0, n, p)
  h[, 1] <- rnorm(n)
  for (j in 2:p) h[, j] <- 0.9 * h[, j - 1] + sqrt(1 - 0.9^2) * rnorm(n)
  h <- h + 0.4 * a
  sweep(h, 2, qnorm(maf), "<") * 1
}
X <- haplotype() + haplotype()
storage.mode(X) <- "double"

Z <- cbind(a, rnorm(n))
colnames(Z) <- c("z1", "z2")
Y <- cbind(
  y1 = 0.5 * X[, 8] - 0.5 * X[, 30] + 0.8 * Z[, 1] + rnorm(n),
  y2 = 0.4 * X[, 45] + 0.5 * Z[, 2] + rnorm(n),
  y3 = 0.6 * Z[, 1] + rnorm(n),
  y4 = 0.5 * X[, 20] + 0.5 * Z[, 1] + rnorm(n)
)
Y[sample(n, 40), "y4"] <- NA

# the finemapping vignette's recipe, verbatim
remove.covariate.effects <- function (X, Z, y) {
  # include the intercept term
  if (any(Z[,1]!=1)) Z = cbind(1, Z)
  A   <- forceSymmetric(crossprod(Z))
  SZy <- as.vector(solve(A,c(y %*% Z)))
  SZX <- as.matrix(solve(A,t(Z) %*% X))
  y <- y - c(Z %*% SZy)
  X <- X - Z %*% SZX
  return(list(X = X,y = y,SZy = SZy,SZX = SZX))
}

fits <- lapply(colnames(Y), function(t) {
  obs <- !is.na(Y[, t])
  out <- remove.covariate.effects(X[obs, ], Z[obs, ], Y[obs, t])
  fit <- susie(out$X, out$y)
  list(
    trait = t,
    pip = fit$pip,
    alpha = fit$alpha,
    mu = fit$mu,
    mu2 = fit$mu2,
    V = fit$V,
    sigma2 = fit$sigma2,
    elbo = fit$elbo,
    niter = fit$niter,
    converged = fit$converged,
    # per-allele posterior mean and sd (scaled back by X's column sd)
    coef = coef(fit)[-1],
    posterior_sd = susie_get_posterior_sd(fit),
    # credible sets: effect (1-based) and members (1-based), by effect
    cs = if (is.null(fit$sets$cs)) list() else {
      o <- order(fit$sets$cs_index)
      lapply(o, function(k) list(effect = fit$sets$cs_index[k],
                                 members = I(sort(fit$sets$cs[[k]]))))
    }
  )
})

ref <- list(
  susieR = as.character(packageVersion("susieR")),
  n = n, p = p,
  X = X, Z = Z, Y = Y,
  fits = fits
)
write_json(ref, file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))),
                          "reference.json"),
           digits = NA, auto_unbox = TRUE, na = "null", matrix = "rowmajor")
cat("wrote reference.json\n")
