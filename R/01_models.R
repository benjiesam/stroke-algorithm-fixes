# Each algorithm as two functions: the version most tutorials run ("default")
# and a version with one targeted repair ("fixed").
# Every function takes (train, test) data frames and returns P(stroke) for test.
# Anything learned from data (imputation, scaling, tuning) is learned on train only.
suppressPackageStartupMessages({
  library(splines); library(glmnet); library(rpart); library(ranger)
  library(xgboost); library(e1071); library(nnet)
})

load_stroke <- function(path = "data/stroke.csv") {
  d <- read.csv(path, na.strings = "N/A")
  d <- d[d$gender != "Other", ]            # one person, no stroke: no level can be estimated
  d$id <- NULL
  names(d)[names(d) == "avg_glucose_level"] <- "glucose"
  for (v in c("gender", "ever_married", "work_type", "Residence_type", "smoking_status"))
    d[[v]] <- factor(d[[v]])
  d
}

impute <- function(tr, te) {               # training median, applied to both parts
  m <- median(tr$bmi, na.rm = TRUE)
  tr$bmi_missing <- as.integer(is.na(tr$bmi)); te$bmi_missing <- as.integer(is.na(te$bmi))
  tr$bmi[is.na(tr$bmi)] <- m; te$bmi[is.na(te$bmi)] <- m
  list(tr = tr, te = te)
}

x_formula <- ~ gender + age + hypertension + heart_disease + ever_married +
  work_type + Residence_type + glucose + bmi + smoking_status
f_main <- update(x_formula, stroke ~ .)
design <- function(d) model.matrix(x_formula, d)[, -1]
scale_pair <- function(a, b) {
  mu <- colMeans(a); s <- apply(a, 2, sd); s[s == 0] <- 1
  list(tr = scale(a, mu, s), te = scale(b, mu, s))
}
folds <- function(y, k) {                  # stratified fold labels
  f <- integer(length(y))
  for (v in unique(y)) { i <- which(y == v); f[i] <- sample(rep_len(seq_len(k), length(i))) }
  f
}
clip    <- function(p, e = 1e-6) pmin(pmax(p, e), 1 - e)
logloss <- function(y, p) { p <- clip(p); -mean(y * log(p) + (1 - y) * log(1 - p)) }
auc     <- function(y, s) { r <- rank(s); n1 <- sum(y)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * (length(y) - n1)) }

# ---- Benchmark ---------------------------------------------------------------
age_only <- function(tr, te) {
  m <- glm(stroke ~ age, binomial, tr); predict(m, te, type = "response")
}

# ---- 1. Logistic regression --------------------------------------------------
# Weak point: a straight line in age, glucose and BMI, and unpenalised estimates.
logit_default <- function(tr, te)
  suppressWarnings(predict(glm(f_main, binomial, tr), te, type = "response"))
# Fix: natural splines plus a ridge penalty chosen by inner cross validation.
logit_fixed <- function(tr, te, indicator = FALSE) {
  kn <- lapply(tr[c("age", "glucose", "bmi")], function(v)
    list(k = unique(quantile(v, c(.25, .5, .75))), b = range(v)))
  X <- function(d) {
    sp <- lapply(names(kn), function(v) {
      z <- pmin(pmax(d[[v]], kn[[v]]$b[1]), kn[[v]]$b[2])
      ns(z, knots = kn[[v]]$k, Boundary.knots = kn[[v]]$b) })
    m <- cbind(design(d)[, !colnames(design(d)) %in% names(kn)], do.call(cbind, sp))
    if (indicator) m <- cbind(m, d$bmi_missing)
    unname(m)
  }
  cv <- cv.glmnet(X(tr), tr$stroke, family = "binomial", alpha = 0,
                  foldid = folds(tr$stroke, 5), lambda.min.ratio = 1e-5)
  as.vector(predict(cv, X(te), s = "lambda.min", type = "response"))
}
# The popular "fix": oversample strokes to 50:50, then fit the same model.
logit_oversampled <- function(tr, te) {
  i <- which(tr$stroke == 1); j <- which(tr$stroke == 0)
  logit_default(tr[c(j, sample(i, length(j), replace = TRUE)), ], te)
}

# ---- 2. Decision tree --------------------------------------------------------
# Weak point: with 5% events no split lowers the error enough, so no tree grows.
tree_default <- function(tr, te)
  predict(rpart(f_main, transform(tr, stroke = factor(stroke)), method = "class"), te)[, "1"]
# Fix: grow with equal priors, prune by cross validation, then undo the priors.
tree_fixed <- function(tr, te) {
  m <- rpart(f_main, transform(tr, stroke = factor(stroke)), method = "class",
             parms = list(prior = c(.5, .5)),
             control = rpart.control(cp = 0.001, minbucket = 40, xval = 10))
  cp <- m$cptable; b <- which.min(cp[, "xerror"])
  one_se <- which(cp[, "xerror"] <= cp[b, "xerror"] + cp[b, "xstd"])[1]
  p <- clip(predict(prune(m, cp[one_se, "CP"]), te)[, "1"], 1e-3)
  pi1 <- mean(tr$stroke); o <- p / (1 - p) * pi1 / (1 - pi1)
  o / (1 + o)
}

# ---- 3. Random forest --------------------------------------------------------
# Weak point: fully grown trees cast 0/1 votes, and the vote share is a poor probability.
rf_default <- function(tr, te) {
  m <- ranger(f_main, transform(tr, stroke = factor(stroke)), num.trees = 500,
              min.node.size = 1, num.threads = 1)
  v <- predict(m, te, predict.all = TRUE, num.threads = 1)$predictions
  rowMeans(v == which(m$forest$levels == "1"))
}
# Fix: a probability forest whose leaf size is tuned on out of bag log loss.
rf_fixed <- function(tr, te) {
  trf <- transform(tr, stroke = factor(stroke))
  fit <- lapply(c(10, 50, 100, 200, 400), function(n)
    ranger(f_main, trf, num.trees = 500, probability = TRUE, min.node.size = n, num.threads = 1))
  ll <- sapply(fit, function(m) logloss(tr$stroke, m$predictions[, "1"]))
  predict(fit[[which.min(ll)]], te, num.threads = 1)$predictions[, "1"]
}

# ---- 4. Gradient boosting (XGBoost) ------------------------------------------
# Weak point: deep trees and a fast learning rate memorise 200 events.
xgb_default <- function(tr, te) {
  m <- xgb.train(list(objective = "binary:logistic", nthread = 1),
                 xgb.DMatrix(design(tr), label = tr$stroke, nthread = 1), nrounds = 100, verbose = 0)
  predict(m, xgb.DMatrix(design(te), nthread = 1))
}
# Fix: shallow trees, slow learning, and early stopping by inner cross validation.
xgb_fixed <- function(tr, te) {
  dtr <- xgb.DMatrix(design(tr), label = tr$stroke, nthread = 1)
  f <- folds(tr$stroke, 5); fl <- lapply(1:5, function(k) which(f == k))
  best <- list(score = Inf)
  for (depth in 1:3) {
    par <- list(objective = "binary:logistic", eval_metric = "logloss", max_depth = depth,
                learning_rate = 0.05, subsample = 0.7, colsample_bytree = 0.7,
                min_child_weight = 5, nthread = 1, seed = sample.int(1e6, 1))
    cv <- xgb.cv(par, dtr, nrounds = 500, folds = fl, early_stopping_rounds = 30, verbose = 0)
    e <- cv$evaluation_log$test_logloss_mean
    if (min(e) < best$score) best <- list(score = min(e), n = which.min(e), par = par)
  }
  m <- xgb.train(best$par, dtr, nrounds = best$n, verbose = 0)
  predict(m, xgb.DMatrix(design(te), nthread = 1))
}

# ---- 5. K nearest neighbours -------------------------------------------------
# Weak point: raw units let glucose and age drown the rest, and 5 neighbours hold few strokes.
knn_prob <- function(Xtr, y, Xte, ks) {
  D <- outer(rowSums(Xte^2), rowSums(Xtr^2), "+") - 2 * tcrossprod(Xte, Xtr)
  t(apply(D, 1, function(d) cumsum(y[order(d)[seq_len(max(ks))]])[ks] / ks))
}
knn_default <- function(tr, te)
  as.vector(knn_prob(design(tr), tr$stroke, design(te), c(5, 5))[, 1])
# Fix: standardise, then choose k by inner cross validated log loss.
knn_fixed <- function(tr, te) {
  ks <- c(25, 50, 100, 150, 200, 300, 400)
  X <- design(tr); f <- folds(tr$stroke, 5); P <- matrix(NA, nrow(X), length(ks))
  for (k in 1:5) { s <- scale_pair(X[f != k, ], X[f == k, ])
    P[f == k, ] <- knn_prob(s$tr, tr$stroke[f != k], s$te, ks) }
  smooth <- function(p, k, y) (p * k + mean(y)) / (k + 1)   # avoids exact zeros
  ll <- sapply(seq_along(ks), function(j) logloss(tr$stroke, smooth(P[, j], ks[j], tr$stroke)))
  k <- ks[which.min(ll)]; s <- scale_pair(X, design(te))
  smooth(knn_prob(s$tr, tr$stroke, s$te, c(k, k))[, 1], k, tr$stroke)
}

# ---- 6. Naive Bayes ----------------------------------------------------------
# Weak point: age, marriage, work and hypertension overlap but are counted as separate evidence.
nb_logodds <- function(tr, te) {
  z <- function(d) transform(d, hypertension = factor(hypertension, 0:1),
                             heart_disease = factor(heart_disease, 0:1), stroke = factor(stroke))
  m <- naiveBayes(f_main, z(tr), laplace = 1)
  r <- predict(m, z(te)[setdiff(names(te), "stroke")], type = "raw")
  qlogis(clip(r[, "1"], 1e-12))
}
nb_default <- function(tr, te) plogis(nb_logodds(tr, te))
# Fix: shrink its log odds with a logistic recalibration fitted on inner out of fold scores.
nb_fixed <- function(tr, te) {
  f <- folds(tr$stroke, 5); s <- numeric(nrow(tr))
  for (k in 1:5) s[f == k] <- nb_logodds(tr[f != k, ], tr[f == k, ])
  b <- coef(glm(tr$stroke ~ s, family = binomial))
  plogis(b[1] + b[2] * nb_logodds(tr, te))
}

# ---- 7. Support vector machine -----------------------------------------------
# Weak point: with rare events the cheapest margin ignores them.
svm_fit <- function(tr, te, ...) {
  m <- svm(design(tr), factor(tr$stroke, 0:1), probability = TRUE, ...)
  attr(predict(m, design(te), probability = TRUE), "probabilities")[, "1"]
}
svm_default <- function(tr, te) svm_fit(tr, te)
# Fix: weight the classes, tune a smoother kernel, keep Platt scaling for probabilities.
svm_fixed <- function(tr, te) {
  X <- design(tr); y <- factor(tr$stroke, 0:1)
  w <- function(y) c("0" = 1, "1" = sum(y == "0") / sum(y == "1"))
  grid <- expand.grid(gamma = c(.002, .02), cost = c(.05, .5)); f <- folds(tr$stroke, 3)
  a <- apply(grid, 1, function(g) mean(sapply(1:3, function(k) {
    m <- svm(X[f != k, ], y[f != k], gamma = g[[1]], cost = g[[2]], class.weights = w(y[f != k]))
    dv <- attr(predict(m, X[f == k, ], decision.values = TRUE), "decision.values")
    if (colnames(dv) == "0/1") dv <- -dv
    auc(tr$stroke[f == k], dv[, 1]) })))
  g <- grid[which.max(a), ]
  svm_fit(tr, te, gamma = g$gamma, cost = g$cost, class.weights = w(y))
}

# ---- 8. Neural network (one hidden layer) ------------------------------------
# Weak point: unscaled inputs saturate the units and one random start decides the fit.
nn_default <- function(tr, te)
  as.vector(predict(nnet(design(tr), tr$stroke, size = 5, entropy = TRUE, trace = FALSE), design(te)))
# Fix: standardise, tune weight decay, and average ten random starts.
nn_fixed <- function(tr, te) {
  fit <- function(X, y, Z, decay, n) rowMeans(sapply(seq_len(n), function(i)
    predict(nnet(X, y, size = 5, entropy = TRUE, decay = decay, maxit = 200, trace = FALSE), Z)))
  X <- design(tr); f <- folds(tr$stroke, 5); dec <- c(1, 5, 20)
  ll <- sapply(dec, function(d) { p <- numeric(nrow(X))
    for (k in 1:5) { s <- scale_pair(X[f != k, ], X[f == k, ])
      p[f == k] <- fit(s$tr, tr$stroke[f != k], s$te, d, 2) }
    logloss(tr$stroke, p) })
  s <- scale_pair(X, design(te)); fit(s$tr, tr$stroke, s$te, dec[which.min(ll)], 10)
}

MODELS <- list(
  age_only = age_only,
  logit_default = logit_default, logit_fixed = logit_fixed, logit_oversampled = logit_oversampled,
  logit_fixed_bmiflag = function(tr, te) logit_fixed(tr, te, indicator = TRUE),
  tree_default = tree_default, tree_fixed = tree_fixed,
  rf_default = rf_default,     rf_fixed = rf_fixed,
  xgb_default = xgb_default,   xgb_fixed = xgb_fixed,
  knn_default = knn_default,   knn_fixed = knn_fixed,
  nb_default = nb_default,     nb_fixed = nb_fixed,
  svm_default = svm_default,   svm_fixed = svm_fixed,
  nn_default = nn_default,     nn_fixed = nn_fixed)
