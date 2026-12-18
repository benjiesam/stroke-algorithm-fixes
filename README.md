# Fixing eight machine learning algorithms on the stroke dataset, and asking whether it mattered

Most notebooks on the Kaggle stroke data report about 95% accuracy. A model that tells every patient "no stroke" also scores 95%, because only 249 of the 5,110 patients had one. This project runs the eight most used classification algorithms as tutorials usually run them, makes one targeted repair to each, and compares both versions with a model that knows only the patient's age.

## Main findings

1. **Repairs rescued the weak defaults.** Six of the eight algorithms ranked patients better after the repair. Naive Bayes ranked no better, but its probabilities went from badly wrong to usable.
2. **Logistic regression did not need repairing.** Splines and a ridge penalty changed its AUC by 0.000 (95% interval −0.005 to 0.005).
3. **Age alone is hard to beat.** It reaches an AUC of 0.834. Of the eight repaired algorithms only XGBoost ranks patients better, by 0.011 (0.001 to 0.020), and none gives clearly better probabilities.
4. **Oversampling bought nothing.** Balancing the classes to 50:50 left the AUC of logistic regression unchanged (0.838 against 0.839) and made it predict 6.7 times as many strokes as occurred.
5. **A missing BMI value predicts stroke.** The stroke rate is 19.9% when BMI is missing and 4.3% when it is recorded. That looks like a trace of how the records were collected.

![Default and repaired versions](figures/01_default_vs_fixed.png)

Each algorithm as usually run (open circle) and after its repair (dot). The dashed line is the model with age alone.

## Data

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) by fedesoriano on Kaggle. The page names no open licence, gives the source as confidential and says "Use only for educational purposes", so **the data are not included here**. `R/00_fetch_data.R` downloads them and checks that the file is the version used for these results. If the download is refused, get the CSV from the page and save it as `data/stroke.csv`.

One patient with gender "Other" was dropped because a single person cannot support an estimate, leaving 5,109.

## What was repaired

| Algorithm | Weak point of the usual version | Repair |
|---|---|---|
| Logistic regression | Straight lines in age, glucose and BMI | Natural splines with a ridge penalty |
| Decision tree | With 5% events no split pays, so the tree never grows | Equal priors while growing, pruning, then priors undone |
| Random forest | Share of 0/1 votes is a poor probability | Probability forest with leaf size tuned on out of bag loss |
| XGBoost | Deep trees and fast learning memorise 200 events | Shallow trees, slow learning, early stopping |
| K nearest neighbours | Raw units, and five neighbours contain few strokes | Standardised inputs, k tuned up to 400 |
| Naive Bayes | Overlapping predictors counted as separate evidence | Log odds shrunk by recalibration |
| Support vector machine | The cheapest margin ignores rare events | Class weights and a tuned smoother kernel |
| Neural network | Unscaled inputs and one random start | Standardised inputs, weight decay, ten starts averaged |

## Validation

Ten repeats of stratified five fold cross validation. Imputation, scaling, tuning and recalibration use only the training part of each fold. Intervals come from 1,000 resamples of patients.

* **AUC** measures ranking: 0.5 is chance and 1 is perfect.
* **Brier skill** measures the probabilities: 0 is no better than giving everyone the average risk, and below 0 is worse.
* **Strokes found in top 20%** is the share of strokes among the fifth of patients with the highest predicted risk.

## Results

| Model | AUC usual | AUC repaired | Brier skill usual | Brier skill repaired | Strokes found in top 20%, repaired |
|---|---|---|---|---|---|
| XGBoost | 0.801 | 0.845 | −0.070 | 0.087 | 69% |
| Logistic regression | 0.839 | 0.839 | 0.083 | 0.080 | 66% |
| Support vector machine | 0.631 | 0.838 | 0.007 | 0.084 | 67% |
| Random forest | 0.816 | 0.835 | 0.043 | 0.086 | 67% |
| Neural network | 0.603 | 0.833 | 0.014 | 0.079 | 66% |
| Naive Bayes | 0.820 | 0.820 | −0.632 | 0.064 | 63% |
| K nearest neighbours | 0.671 | 0.791 | −0.095 | 0.056 | 57% |
| Decision tree | 0.498 | 0.777 | 0.000 | 0.057 | 52% |
| *Age alone* | *0.834* | | *0.081* | | *64%* |

With the customary cut off of 0.5, every repaired model finds under 1% of strokes while scoring 95% accuracy. The fault lies in the cut off. Flagging the riskiest 20% instead finds 69% of strokes with repaired XGBoost, and 64% with age alone. About 17% of the patients XGBoost flags had a stroke.

![Calibration](figures/02_calibration.png)

Predicted risk against the observed share with a stroke. Points on the dashed line are well calibrated. Bands with fewer than 20 patients per repeat are left out, as is the usual decision tree, which gives everyone the same risk. The repaired models still overstate risk somewhat above 20%.

![Gain over age](figures/03_gain_over_age.png)

Difference in AUC between each repaired algorithm and age alone, with 95% intervals.

### The overall AUC flatters every model

Much of the 0.83 comes from telling children and young adults apart from the elderly. Within an age band, ranking is far harder:

| Patients | Number | Strokes | Age alone | Usual logistic | Repaired XGBoost |
|---|---|---|---|---|---|
| All ages | 5,109 | 249 | 0.834 | 0.839 | 0.845 |
| 18 and over | 4,253 | 247 | 0.806 | 0.812 | 0.817 |
| 50 and over | 2,210 | 229 | 0.673 | 0.690 | 0.703 |
| 65 and over | 1,027 | 159 | 0.605 | 0.618 | 0.618 |

Among patients aged 50 and over the gain of XGBoost over age alone is 0.030 (0.007 to 0.054). The other predictors therefore help more where it counts than the headline figure suggests. This check was added after seeing the main results, so treat it as exploratory.

### The missing BMI trap

After adjusting for age, hypertension, heart disease and glucose, the odds of stroke are 3.7 times higher (2.5 to 5.6) when BMI is missing. Adding a "BMI missing" flag to the repaired logistic model lifts its AUC by 0.009 (0.003 to 0.015), about as much as anything else tried here. It was kept out of the main comparison because it probably reflects record keeping, such as patients too ill to be weighed, and would not carry over to another hospital. The data cannot confirm the reason.

## Limitations

* The source is confidential. It is not known who was sampled, where, or whether predictors were recorded before the stroke. These are associations, and **nothing here should guide care**.
* With 249 strokes, small differences between the leading models are uncertain. The intervals resample patients without refitting the models, so they are probably somewhat too narrow.
* Intervals are not adjusted for multiple comparisons. The lower limit for XGBoost against age alone is 0.001, so that finding is fragile.
* Each repair is one reasonable choice with a small tuning grid. A longer search could change the order of the models.
* "Usual" means package defaults in R or the common tutorial setting. Python defaults differ in places.
* There is no external validation. Missing BMI was filled with the training median, and "Unknown" smoking status was kept as its own category.

## Run it

```
Rscript -e 'renv::restore()'
Rscript run_all.R
```

Run both from the project folder. The full run took about 12 minutes on two cores, and a second run from a clean copy reproduced the result tables exactly. Package versions are in `renv.lock` and `output/session_info.txt`. If `renv` cannot restore `xgboost` 3.4.2.1, install it from CRAN.

| File | Purpose |
|---|---|
| `R/01_models.R` | All algorithms, usual and repaired, side by side |
| `R/02_run_cv.R` | Cross validation |
| `R/03_evaluate.R` | Scores, intervals, data audit |
| `R/04_figures.R` | Figures |
| `output/` | Result tables as CSV |

## AI use

I used AI coding tools (Claude, by Anthropic) to write much of the R code and this README, and I checked each result against the data myself.
