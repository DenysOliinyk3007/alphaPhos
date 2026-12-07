# Reference values for alphaphos.stats.linear_model_observed, computed with R limma.
#
# Usage:  Rscript limma_observed_reference.R <dir>
#
# <dir> holds the inputs written by limma_observed_reference.py:
#   y_groups.csv / meta_groups.csv   features x samples, NA = missing; sample, group, batch
#   y_blocks.csv / meta_blocks.csv   features x samples;               sample, disease, region, patient
# and receives ref_groups.csv, ref_blocks.csv (one row per feature) and
# ref_scalars.csv (name, value).  limma is used as a black box; nothing here is
# derived from its source code.

suppressMessages(library(limma))

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]

num <- function(v) sprintf("%.13g", as.numeric(v))
write_ref <- function(cols, name) {
  out <- as.data.frame(lapply(cols, num), check.names = FALSE)
  write.table(out, file.path(dir, name), sep = ",", quote = FALSE, row.names = FALSE)
}
named <- function(m, prefix) {
  m <- as.matrix(m)
  setNames(lapply(seq_len(ncol(m)), function(j) m[, j]), paste0(prefix, "_", colnames(m)))
}

# eBayes refuses an NA trend covariate, so features without any observation are
# left out of the moderation and written back as NA.
eb_full <- function(fit, trend, legacy) {
  keep <- is.finite(fit$Amean)
  eb <- eBayes(fit[keep, ], trend = trend, legacy = legacy)
  n <- length(keep)
  full_mat <- function(x) {
    out <- matrix(NA_real_, n, ncol(x), dimnames = list(NULL, colnames(x)))
    out[keep, ] <- x
    out
  }
  full_vec <- function(x) {
    out <- rep(NA_real_, n)
    out[keep] <- rep_len(x, sum(keep))
    out
  }
  list(t = full_mat(eb$t), p = full_mat(eb$p.value), s2_post = full_vec(eb$s2.post),
       df_total = full_vec(eb$df.total), s2_prior = full_vec(eb$s2.prior),
       df_prior = eb$df.prior[1],
       F = if (is.null(eb$F)) NULL else full_vec(eb$F),
       F_p = if (is.null(eb$F.p.value)) NULL else full_vec(eb$F.p.value))
}

scalars <- list(limma_version = NA_real_)
cols <- list()

# ---------------------------------------------------------------------------
# Scenario A: three groups, cell-means design, missing values.  The design is
# orthogonal, so contrasts.fit is exact here.
# ---------------------------------------------------------------------------
y <- as.matrix(read.csv(file.path(dir, "y_groups.csv"), row.names = 1, check.names = FALSE))
meta <- read.csv(file.path(dir, "meta_groups.csv"), stringsAsFactors = FALSE)
stopifnot(identical(colnames(y), meta$sample))
group <- factor(meta$group, levels = c("A", "B", "C"))
batch <- factor(meta$batch)

design <- model.matrix(~ 0 + group)
colnames(design) <- levels(group)
fit <- lmFit(y, design)
cm <- makeContrasts(B_vs_A = B - A, C_vs_A = C - A, C_vs_B = C - B, levels = design)
fit2 <- contrasts.fit(fit, cm)
cols <- c(cols, named(fit2$coefficients, "coef"), named(fit2$stdev.unscaled, "su"),
          list(sigma = fit2$sigma, df_residual = fit2$df.residual, amean = fit2$Amean))

for (spec in list(list("const", FALSE, TRUE), list("trend", TRUE, TRUE),
                  list("newconst", FALSE, FALSE), list("newtrend", TRUE, FALSE))) {
  tag <- spec[[1]]
  eb <- eb_full(fit2, spec[[2]], spec[[3]])
  cols <- c(cols, named(eb$t, paste0(tag, "_t")), named(eb$p, paste0(tag, "_p")))
  cols[[paste0(tag, "_s2_post")]] <- eb$s2_post
  cols[[paste0(tag, "_df_total")]] <- eb$df_total
  cols[[paste0(tag, "_s2_prior")]] <- eb$s2_prior
  scalars[[paste0(tag, "_df_prior")]] <- eb$df_prior
}

# F over two independent contrasts.  limma computes it from the t-statistics
# with ONE correlation matrix for all features.
eb_f <- eb_full(contrasts.fit(fit, cm[, 1:2]), FALSE, TRUE)
cols$F_limma <- eb_f$F
cols$F_p_limma <- eb_f$F_p

# ---------------------------------------------------------------------------
# Scenario B: group + batch (not orthogonal).  The exact reference is the
# treatment coding, in which each contrast of interest is itself a coefficient.
# ---------------------------------------------------------------------------
fit_b <- lmFit(y, model.matrix(~ group + batch))
cols$b_coef_B_vs_A <- fit_b$coefficients[, "groupB"]
cols$b_coef_C_vs_A <- fit_b$coefficients[, "groupC"]
cols$b_su_B_vs_A <- fit_b$stdev.unscaled[, "groupB"]
cols$b_su_C_vs_A <- fit_b$stdev.unscaled[, "groupC"]
cols$b_sigma <- fit_b$sigma
cols$b_df_residual <- fit_b$df.residual

# The same contrasts through contrasts.fit from the cell-means coding, which
# limma documents as approximate when there are missing values.
design_b0 <- model.matrix(~ 0 + group + batch)
colnames(design_b0) <- c("A", "B", "C", "batch2")
fit_b0 <- contrasts.fit(lmFit(y, design_b0),
                        makeContrasts(B_vs_A = B - A, C_vs_A = C - A, levels = design_b0))
cols$b_su_contrastsfit_B_vs_A <- fit_b0$stdev.unscaled[, "B_vs_A"]
cols$b_su_contrastsfit_C_vs_A <- fit_b0$stdev.unscaled[, "C_vs_A"]

write_ref(cols, "ref_groups.csv")

# ---------------------------------------------------------------------------
# Scenario C: repeated measures.  Patients nested in disease, regions crossed.
# ---------------------------------------------------------------------------
yb <- as.matrix(read.csv(file.path(dir, "y_blocks.csv"), row.names = 1, check.names = FALSE))
mb <- read.csv(file.path(dir, "meta_blocks.csv"), stringsAsFactors = FALSE)
stopifnot(identical(colnames(yb), mb$sample))
disease <- factor(mb$disease, levels = c("ctrl", "dis"))
region <- factor(mb$region)
design_c <- model.matrix(~ disease + region)

dc <- duplicateCorrelation(yb, design_c, block = mb$patient)
scalars$consensus_correlation <- dc$consensus.correlation
blocks <- list(rho = tanh(dc$atanh.correlations))

fit_c <- lmFit(yb, design_c, block = mb$patient, correlation = dc$consensus.correlation)
eb_c <- eb_full(fit_c[, "diseasedis"], FALSE, TRUE)
blocks$c_coef <- fit_c$coefficients[, "diseasedis"]
blocks$c_su <- fit_c$stdev.unscaled[, "diseasedis"]
blocks$c_sigma <- fit_c$sigma
blocks$c_df_residual <- fit_c$df.residual
blocks$c_t <- eb_c$t[, 1]
blocks$c_p <- eb_c$p[, 1]
scalars$c_df_prior <- eb_c$df_prior

# The same fit at a fixed correlation, so that the generalised least squares
# arithmetic is checked independently of the consensus estimate.
fit_c5 <- lmFit(yb, design_c, block = mb$patient, correlation = 0.5)
blocks$c5_coef <- fit_c5$coefficients[, "diseasedis"]
blocks$c5_su <- fit_c5$stdev.unscaled[, "diseasedis"]
blocks$c5_sigma <- fit_c5$sigma
blocks$c5_df_residual <- fit_c5$df.residual
write_ref(blocks, "ref_blocks.csv")

scalars$limma_version <- NULL
out <- data.frame(name = names(scalars), value = num(unlist(scalars)))
out <- rbind(out, data.frame(name = "limma_version", value = as.character(packageVersion("limma"))))
write.table(out, file.path(dir, "ref_scalars.csv"), sep = ",", quote = FALSE, row.names = FALSE)
cat("limma", as.character(packageVersion("limma")), "reference written to", dir, "\n")
