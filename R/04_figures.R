suppressPackageStartupMessages({ library(ggplot2); library(patchwork) })
source("R/01_models.R")
perf <- read.csv("output/performance.csv"); dif <- read.csv("output/differences.csv")
z <- readRDS("output/oof_predictions.rds")
nm <- c(logit = "Logistic regression", tree = "Decision tree", rf = "Random forest", xgb = "XGBoost",
        knn = "K nearest neighbours", nb = "Naive Bayes", svm = "Support vector machine", nn = "Neural network")
key <- function(m) sub("_(default|fixed)$", "", m); GREY <- "#6B6B6B"; BLUE <- "#0B5FA5"
theme_set(theme_classic(base_size = 9) + theme(axis.text = element_text(size = 7.5, colour = "black"),
  plot.title = element_text(size = 9), strip.background = element_blank(), strip.text = element_text(size = 8.5, hjust = 0),
  legend.position = "top", legend.title = element_blank(), legend.text = element_text(size = 8), plot.tag = element_text(face = "bold", size = 10)))
save <- function(p, f, h) ggsave(file.path("figures", f), p, width = 7.2, height = h, dpi = 300, bg = "white")

# Shows: Default and repaired algorithms: paired dots by algorithm, AUC left, Brier skill right. Every repaired model except logistic regression and Naive Bayes ranks better than its default; few pass age alone.
# Methods:
# 1. Each algorithm was scored on held out patients in ten repeats of five fold cross validation.
# 2. Dots show the score averaged over the ten repeats, for the default and the repaired version.
# 3. The dashed line is a logistic model that uses age and nothing else.
# 4. Naive Bayes by default falls outside the right panel, so its value is written at the edge.
e <- subset(perf, key(model) %in% names(nm) & grepl("_(default|fixed)$", model))
e$alg <- factor(nm[key(e$model)], nm[key(with(subset(e, grepl("fixed", model)), model[order(auc)]))])
e$version <- ifelse(grepl("fixed", e$model), "With fix", "Default"); a0 <- perf[perf$model == "age_only", ]
dumb <- function(v, lab, lo) { e$x <- pmax(e[[v]], lo)
  ggplot(e, aes(x, alg)) + geom_vline(xintercept = a0[[v]], linetype = 2, linewidth = .4) +
    geom_line(aes(group = alg), colour = "grey75", linewidth = .8) +
    geom_point(data = subset(e, version == "With fix"), aes(colour = version, shape = version), size = 1.9) +
    geom_point(data = subset(e, version == "Default"), aes(colour = version, shape = version), size = 3, stroke = .8) +
    scale_colour_manual(values = c(Default = GREY, "With fix" = BLUE)) + scale_shape_manual(values = c(Default = 1, "With fix" = 16)) +
    labs(x = lab, y = NULL) }
A <- dumb("auc", "AUC (higher = better)", 0) + scale_x_continuous(limits = c(.48, .92), breaks = seq(.5, .9, .1)) +
  annotate("text", x = a0$auc + .006, y = .62, label = "age alone", hjust = 0, size = 2.7) + ggtitle("Ranking patients by risk")
B <- dumb("brier_skill", "Brier skill (0 = predicting the average)", -.13) +
  scale_x_continuous(limits = c(-.135, .115), breaks = c(-.1, -.05, 0, .05, .1)) + geom_vline(xintercept = 0, linewidth = .3, colour = "grey60") +
  annotate("text", x = -.124, y = which(levels(e$alg) == "Naive Bayes"), hjust = 0, vjust = -0.7, size = 2.7,
           label = sprintf("< off scale: %.2f", e$brier_skill[e$model == "nb_default"])) +
  theme(axis.text.y = element_blank()) + ggtitle("Quality of the probabilities")
save(A + B + plot_layout(guides = "collect", widths = c(1, 1)) + plot_annotation(tag_levels = "a") & theme(legend.position = "top"), "01_default_vs_fixed.png", 3.5)

# Shows: Calibration by algorithm: small panels, predicted risk across, observed stroke rate up, default and repaired. Repaired models lie near the diagonal; oversampled logistic, Naive Bayes, XGBoost and nearest neighbour defaults lie far below it.
# Methods:
# 1. Held out predictions were sorted into eight bands of predicted risk.
# 2. Each dot compares the mean predicted risk in a band with the share who had a stroke, pooled over the ten repeats.
# 3. Bands with fewer than 20 patients per repeat were left out.
# 4. The default tree is missing because it gives every patient the same risk.
br <- c(0, .01, .03, .06, .1, .2, .35, .6, 1.0001)
cal <- do.call(rbind, lapply(c(setdiff(e$model, c("tree_default")), "logit_oversampled"), function(m) {
  p <- as.vector(z$P[[m]]); y <- rep(z$y, ncol(z$P[[m]])); b <- cut(p, br, right = FALSE)
  r <- data.frame(model = m, pred = tapply(p, b, mean), obs = tapply(y, b, mean), n = as.vector(table(b)) / ncol(z$P[[m]]))
  r[r$n >= 20 & !is.na(r$pred), ] }))
cal$alg <- factor(ifelse(cal$model == "logit_oversampled", nm["logit"], nm[key(cal$model)]), nm)
cal$version <- ifelse(cal$model == "logit_oversampled", "Oversampled to 50:50", ifelse(grepl("fixed", cal$model), "With fix", "Default"))
C <- ggplot(cal, aes(pred, obs, colour = version, shape = version)) + geom_abline(linetype = 2, linewidth = .3) +
  geom_line(linewidth = .5) + geom_point(size = 1.7) + facet_wrap(~alg, nrow = 2) +
  scale_colour_manual(values = c(Default = GREY, "With fix" = BLUE, "Oversampled to 50:50" = "#C24E00")) +
  scale_shape_manual(values = c(Default = 1, "With fix" = 16, "Oversampled to 50:50" = 17)) +
  scale_x_continuous(labels = function(x) paste0(100 * x, "%"), breaks = c(0, .5, 1), limits = c(0, 1)) +
  scale_y_continuous(labels = function(x) paste0(100 * x, "%"), limits = c(0, .5)) +
  labs(x = "Predicted risk of stroke", y = "Observed share with stroke") + theme(panel.spacing.x = unit(12, "pt"))
save(C, "02_calibration.png", 4)

# Shows: Gain over age alone: interval plot, AUC difference across, repaired algorithms up. Only XGBoost's interval lies above zero, at 0.011; tree and nearest neighbours lie below zero.
# Methods:
# 1. Each repaired algorithm's AUC was compared with a logistic model that uses age alone, on the same held out patients.
# 2. Bars are 95% percentile intervals from 1000 resamples of patients, without refitting the models.
# 3. The intervals are not adjusted for making eight comparisons.
g <- subset(dif, versus == "age_only"); g$alg <- reorder(nm[key(g$model)], g$d_auc)
G <- ggplot(g, aes(d_auc, alg)) + geom_vline(xintercept = 0, linetype = 2, linewidth = .4) +
  geom_errorbar(aes(xmin = d_auc_lo, xmax = d_auc_hi), width = 0, linewidth = .7, colour = BLUE, orientation = "y") +
  geom_point(size = 2.4, colour = BLUE) + labs(x = "Difference in AUC from a model with age alone (right = better)", y = NULL)
save(G, "03_gain_over_age.png", 2.7)
