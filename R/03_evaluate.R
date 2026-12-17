# Scores the out of fold predictions and writes the result tables.
source("R/01_models.R")
z <- readRDS("output/oof_predictions.rds"); P <- z$P; y <- z$y; R <- ncol(P[[1]]); n <- length(y)

top_k <- function(p, share = 0.2) {        # flag the riskiest 20%; ties broken at random
  flag <- logical(length(p)); flag[order(-p, runif(length(p)))[seq_len(round(share * length(p)))]] <- TRUE; flag }
calibration <- function(y, p) {            # slope 1 and mean ratio 1 are ideal
  if (sd(p) < 1e-3) return(NA)             # no spread, so a slope has no meaning
  unname(coef(suppressWarnings(glm(y ~ qlogis(clip(p, 1e-4)), family = binomial)))[2]) }
score <- function(y, p) { f <- top_k(p); hit <- p >= 0.5
  c(auc = auc(y, p), brier_skill = 1 - mean((p - y)^2) / (mean(y) * (1 - mean(y))),
    cal_slope = calibration(y, p), mean_ratio = mean(p) / mean(y),
    accuracy_50 = mean(hit == y), sens_50 = mean(hit[y == 1]),
    sens_top20 = mean(f[y == 1]), ppv_top20 = mean(y[f])) }
set.seed(1)
tab <- t(sapply(P, function(M) rowMeans(apply(M, 2, function(p) score(y, p)))))

# Patient bootstrap: resample people, recompute each repeat's score, average over repeats.
# It captures sampling of patients but does not refit the models.
B <- 1000; set.seed(2)
boot <- array(NA_real_, c(B, length(P), 2), list(NULL, names(P), c("auc", "brier_skill")))
for (b in seq_len(B)) { i <- sample.int(n, replace = TRUE); yb <- y[i]; b0 <- mean(yb) * (1 - mean(yb))
  for (m in names(P)) { M <- P[[m]][i, ]
    boot[b, m, 1] <- mean(apply(M, 2, function(p) auc(yb, p)))
    boot[b, m, 2] <- 1 - mean((M - yb)^2) / b0 } }
saveRDS(boot, "output/bootstrap.rds")
q <- function(x) quantile(x, c(.025, .975), names = FALSE)
out <- data.frame(model = rownames(tab), round(tab, 4), row.names = NULL)
for (s in c("auc", "brier_skill")) { ci <- apply(boot[, , s], 2, q)
  out[paste0(s, c("_lo", "_hi"))] <- round(t(ci), 4) }
write.csv(out, "output/performance.csv", row.names = FALSE)

pairs <- rbind(
  cbind(paste0(c("logit", "tree", "rf", "xgb", "knn", "nb", "svm", "nn"), "_fixed"),
        paste0(c("logit", "tree", "rf", "xgb", "knn", "nb", "svm", "nn"), "_default")),
  c("logit_oversampled", "logit_default"), c("logit_fixed_bmiflag", "logit_fixed"),
  cbind(paste0(c("logit", "tree", "rf", "xgb", "knn", "nb", "svm", "nn"), "_fixed"), "age_only"))
dif <- do.call(rbind, apply(pairs, 1, function(k) { r <- data.frame(model = k[1], versus = k[2])
  for (s in c("auc", "brier_skill")) { ci <- q(boot[, k[1], s] - boot[, k[2], s])
    r[paste0("d_", s)] <- round(tab[k[1], s] - tab[k[2], s], 4)
    r[paste0("d_", s, c("_lo", "_hi"))] <- round(ci, 4) }
  r }))
write.csv(dif, "output/differences.csv", row.names = FALSE)

# Data audit numbers quoted in the README
raw <- read.csv("data/stroke.csv", na.strings = "N/A"); miss <- is.na(raw$bmi)
m0 <- glm(stroke ~ age + hypertension + heart_disease + avg_glucose_level, binomial, raw)
m1 <- update(m0, . ~ . + is.na(bmi))
audit <- data.frame(item = c("patients", "strokes", "bmi_missing", "stroke_rate_bmi_missing",
  "stroke_rate_bmi_present", "odds_ratio_bmi_missing_adjusted", "or_lo", "or_hi", "strokes_under_40"),
  value = round(c(nrow(raw), sum(raw$stroke), sum(miss), mean(raw$stroke[miss]), mean(raw$stroke[!miss]),
  exp(coef(m1)[["is.na(bmi)TRUE"]]), exp(confint.default(m1)["is.na(bmi)TRUE", ]), sum(raw$stroke[raw$age < 40])), 4))
write.csv(audit, "output/data_audit.csv", row.names = FALSE)

# Ranking inside age bands: much of the overall AUC is just old versus young.
raw <- raw[raw$gender != "Other", ]
bands <- list("All ages" = raw$age >= 0, "18 and over" = raw$age >= 18, "50 and over" = raw$age >= 50, "65 and over" = raw$age >= 65)
sub <- do.call(rbind, lapply(names(bands), function(b) { i <- bands[[b]]
  data.frame(band = b, patients = sum(i), strokes = sum(y[i]),
    t(sapply(P[c("age_only", "logit_default", "xgb_fixed")], function(M) round(mean(apply(M[i, ], 2, function(p) auc(y[i], p))), 4)))) }))
write.csv(sub, "output/auc_by_age_band.csv", row.names = FALSE)
i50 <- which(bands[["50 and over"]]); set.seed(3)      # interval for the 50 and over gain
g50 <- replicate(1000, { i <- sample(i50, replace = TRUE)
  mean(sapply(seq_len(R), function(r) auc(y[i], P$xgb_fixed[i, r]) - auc(y[i], P$age_only[i, r]))) })
d50 <- data.frame(band = "50 and over", comparison = "xgb_fixed minus age_only",
  d_auc = round(sub$xgb_fixed[3] - sub$age_only[3], 4), lo = round(q(g50)[1], 4), hi = round(q(g50)[2], 4))
write.csv(d50, "output/gain_50_and_over.csv", row.names = FALSE); print(d50)
print(out); print(dif); print(audit); print(sub)
