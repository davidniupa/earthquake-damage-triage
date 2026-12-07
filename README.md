# Gradient boosting for post-earthquake building triage

After a big earthquake there are far more damaged buildings than engineers to inspect them, so
someone has to decide where to go first. This project looks at whether gradient-boosted trees
trained on basic building records (age, floors, materials, foundation, location) can make that
ranking, and whether the output is reliable enough to act on. Data: 260,601 buildings surveyed
after the 2015 Gorkha earthquake in Nepal.

It started as a LightGBM notebook for a paper. This repo is the cleaned-up version: three
boosting libraries plus baselines, a triage score with explicit thresholds, a test on regions the
model hasn't seen, and SHAP. Everything runs on a laptop CPU.

**Acknowledgments:**

I am grateful to Hamid Foroughi for his mentorship, technical guidance, and continued support throughout this research. 

I thank the University of California for supporting this work through the UC Student Development Award and the UC Undergraduate Research Travel Award.

**Paper:** [Interpretable Gradient Boosting for Post-Earthquake Building Triage: Evidence from the
2015 Gorkha, Nepal Earthquake](Niu_Foroughi_2026_Earthquake_Triage_Paper.pdf) (YiChen Niu and
Hamid Foroughi). This is an updated version of the work presented at the Seismological Society of
America 2026 Annual Meeting, rewritten around the results in this repo. The paper reports the
default LightGBM (the original configuration); the numbers below use the tuned model, so they are
slightly higher.

![Triage operating curve](results/figures/triage_operating_curve.png)

If you only inspect the buildings the model labels grade 3, you miss 36% of the actual grade-3
buildings. Ranking by the triage score lets you pick the trade-off instead: a cutoff of 66.6
flags 39% of buildings and catches 78% of grade-3 ones, and a cutoff of 58.1 catches 90% while
flagging 57% (holdout set, 52,121 buildings).

## Results

5-fold CV on the 80% training split (± is the 95% CI over folds). The 20% holdout was only used
at the end. From [`results/metrics/cv_summary.csv`](results/metrics/cv_summary.csv):

| Model | Accuracy | Macro-F1 | Grade-3 recall | QWK | Log loss | Fit time / fold |
|---|---|---|---|---|---|---|
| LightGBM (tuned) | 0.745 ± 0.002 | 0.693 | 0.631 | 0.613 | 0.575 | 97 s |
| XGBoost (tuned) | 0.744 ± 0.003 | 0.691 | 0.633 | 0.610 | 0.577 | 40 s |
| LightGBM (default) | 0.733 ± 0.002 | 0.674 | 0.599 | 0.588 | 0.601 | 13 s |
| XGBoost (default) | 0.730 ± 0.001 | 0.671 | 0.597 | 0.583 | 0.606 | 20 s |
| Random forest | 0.713 ± 0.001 | 0.635 | 0.526 | 0.535 | 0.649 | 11 s |
| CatBoost (default) | 0.711 ± 0.002 | 0.639 | 0.553 | 0.545 | 0.645 | 220 s |
| Logistic regression | 0.669 ± 0.001 | 0.587 | 0.518 | 0.478 | 0.699 | 4 s |
| Majority class | 0.569 ± 0.000 | 0.242 | 0.000 | 0.000 | 0.913 | <1 s |

Accuracy here is the same as micro-F1, the competition metric. On the holdout, tuned LightGBM
gets 0.751 accuracy and 0.700 macro-F1 ([`holdout_metrics.csv`](results/metrics/holdout_metrics.csv)).

![Model comparison](results/figures/model_comparison.png)

## Findings

- **LightGBM and XGBoost are tied.** Both beat random forest by about 3 points of accuracy and
  logistic regression by about 8, and their CIs overlap. XGBoost trains in less than half the
  time. Tuning added 1.2–1.4 points of accuracy and 3–4 points of grade-3 recall.
- **The decision rule matters as much as the model.** The probabilities are well calibrated
  (top-label ECE 0.009), which is what makes an expected-value score reasonable. Ranking by
  P(grade 3) alone works about as well: 56.0% vs 56.6% of buildings flagged for 90% recall.
  The 1–100 score is mostly easier to communicate.
- **Location does most of the work, and it doesn't transfer.** Region ID is the top feature for
  all three boosters. Holding out whole regions drops accuracy from 0.745 to 0.553 and grade-3
  recall from 0.631 to 0.099. Without location features the drop is smaller (0.563 / 0.251), but
  the model is weaker everywhere. The region IDs are probably a stand-in for shaking intensity,
  which isn't in the data.
- **Some categorical codes can be decoded.** Ground floor `v` co-occurs with cement or RC
  construction 82% of the time, and 87% of foundation `i` buildings have an RC superstructure.
  Both lower grade-3 risk (SHAP shifts of −0.83 and −0.65). See
  [`codebook_evidence.csv`](results/metrics/codebook_evidence.csv).
- **The three boosters agree on what matters** (Spearman 0.97–0.99 between their importance
  rankings). The riskiest 10% of buildings are 94% mud-mortar stone with a median age of 20; the
  safest 10% have a median age of 5 and a lot of cement-brick and RC
  ([`archetypes.csv`](results/metrics/archetypes.csv)).

![SHAP direction for grade 3](results/figures/shap_direction_grade3.png)

## Running it

Needs [uv](https://docs.astral.sh/uv/) (and `brew install libomp` on macOS). Download the data
as described in [`data/README.md`](data/README.md), then:

```bash
make setup
make test            # synthetic data, runs in a few seconds
make test-all        # includes real-data checks
make all             # full pipeline, ~4 h on an M-series MacBook
```

`make all` runs `benchmark → triage → spatial → interpret → figures → notebooks`. The steps can
also be run one at a time (`make help`). On macOS, run long jobs with `caffeinate -i` so the
machine doesn't sleep. `make test-all` includes a test that the default LightGBM pipeline
reproduces the original notebook's confusion matrix exactly.

Some details:

- Fixed stratified 80/20 holdout (seed 42, same as the original notebook). Tuning and model
  selection only touch the 80%.
- Optuna, 25 trials each for LightGBM and XGBoost, log-loss objective with early stopping.
  CatBoost isn't tuned: a single tuned-size fit took about 25 minutes.
- One-hot encoding for everything except CatBoost, which uses its native categorical handling.
- Triage score = P(1)·1 + P(2)·50.5 + P(3)·100, with bands at 33.3 and 66.6.
- Spatial test: `GroupKFold` over the 31 top-level regions.
- SHAP: TreeExplainer on 5,000 holdout rows per model, with one-hot columns summed back to the
  original feature. Interaction values use 1,000 rows.

## Layout

```
configs/experiment.yaml   all settings
src/gbm_quake/            data, models, tuning, evaluation, triage, SHAP, plots
scripts/                  pipeline steps; write results/metrics and results/figures
notebooks/                01 data · 02 models · 03 triage score · 04 SHAP
results/                  metrics (CSV) and figures
tests/                    pytest
```

## Limitations

- One earthquake, one country. The spatial test shows the model doesn't carry over well to new
  regions, so it shouldn't be used elsewhere without local data.

## Data and license

Data from DrivenData's
[Richter's Predictor](https://www.drivendata.org/competitions/57/nepal-earthquake/), collected by
Kathmandu Living Labs and the Central Bureau of Statistics, National Planning Commission
Secretariat of Nepal. Code under the [MIT license](LICENSE).
