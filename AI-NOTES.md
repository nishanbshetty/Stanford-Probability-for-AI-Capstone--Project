# AI notes

## Project decisions (student)

- **Question:** Which everyday symptoms most strongly shift the probability of early-stage diabetes?
- **Guess before looking:** Excessive thirst (*Polydipsia*) or frequent urination (*Polyuria*) shifts the probability of early-stage diabetes the most.
- **Dataset:** UCI Early Stage Diabetes Risk Prediction Dataset (#529, 520 symptom questionnaires).
- **Models chosen:**
  1. Constant baseline Bernoulli (training base rate).
  2. Single-symptom Bernoulli models ($\theta_1$ when symptom is present, $\theta_0$ when absent).
  3. Combined logistic regression ($\sigma$ of a weighted sum across all 14 symptoms, 15 parameters total).
- **Locked test set:** 25% of rows (130 records) locked away before fitting any parameters using deterministic seed `2026`, and opened once in Section 4 of the app.

## What AI helped build

- **`tools/prepare_data.mjs`:** Parsed `data-raw/diabetes_data_upload.csv`, performed the 75/25 split (390 training / 130 locked test records) with fixed seed `2026`, fitted the single-symptom Bernoulli parameters and 14-symptom logistic regression weights strictly on the training set, and exported `app/diabetes-train.json`, `app/diabetes-test.json`, and `app/diabetes-model.json`.
- **`app/diabetesHelpers.ts`:** Implemented `sigmoid`, `log10Likelihood`, `predictLogisticRecord`, `evaluateBernoulliOnSet`, and `computeCalibration` (average gap and `calibrated` / `overconfident` / `underconfident` verdicts).
- **`app/App.tsx` & `app/App.css`:** Built the interactive React app with symptom inspection, an interactive 14-symptom logistic regression calculator, Recharts visualizations, model comparison tables, calibration charts, and the one-way locked test set reveal; refined chart accessibility (≥16 px tooltips, ≥3:1 chart colors, Y-axis label layout) and deduplicated the shared calibration chart component.
- **`SOURCES.md` & `AI-NOTES.md`:** Documented the UCI #529 dataset citation, license (`CC BY 4.0`), derived JSON files, and this AI-use log.
