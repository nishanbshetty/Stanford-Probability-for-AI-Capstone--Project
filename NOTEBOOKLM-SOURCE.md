# Early-Stage Diabetes Symptom Probability — Complete Project Source for NotebookLM

> **How to use this file in NotebookLM:** Upload `NOTEBOOKLM-SOURCE.md` as a source in NotebookLM. It contains every verified number, model story, test result, source citation, and course formatting rule from this Stanford *Probability for AI* final project so NotebookLM can generate your **thumbnail brief/visual**, **60-second video script/overview**, and **2-page writeup** without inventing any numbers.

---

## 1. Deliverables & Course Rules (Follow Strictly)

### Required wording (Stanford *Probability for AI*)
- Describe each **model** as a probabilistic story with **parameters** (say **parameter**, never "knob").
- **Score** means **$\log_{10}$ likelihood** (higher / less negative is better).
- **Locked test set**: 25% of the data (`130` records) was locked away before looking at any outcomes or fitting parameters, and opened once at the end.
- **Calibration**: Use **calibrated**, **overconfident**, or **underconfident**, and report only the **average gap** (in percentage points).
- **Honesty & Data**: Do not invent numbers. State clearly that this is a clinical questionnaire cohort (`61.3%` positive in training), so probabilities reflect patients in this survey rather than the general population.

### Target Deliverable 1: Thumbnail (Required for every project)
- **Format:** One 16:9 image, at least `640 × 360` px (template is `1280 × 720` px), PNG or JPG.
- **Design constraints:** Keep the title short (~5 words) inside the main safe area (`64px` margin). Leave the **bottom-right corner** clear for the showcase's `1:00` video length badge.
- **Suggested title:** `Which Symptoms Predict Diabetes?`
- **Suggested subtitle:** `Bernoulli & Logistic Models on 520 Questionnaires`
- **Visual concept:** A clean medical/probability card comparing the top two symptoms (*Excessive thirst* `96.6%` vs `32.2%`, *Frequent urination* `93.8%` vs `29.4%`) alongside a smooth sigmoid curve $\sigma(z)$.

### Target Deliverable 2: 60-Second Video (~140 spoken words; skip if under 18)
- **0–15s (~35 words) — Why it's interesting:** Open with the question before introducing yourself; explain who cares (patients and primary-care clinicians deciding which everyday symptoms warrant screening).
- **15–40s (~60 words) — The probability highlight:** Name the two models (single-symptom Bernoulli with $\theta_1, \theta_0$, and 14-symptom logistic regression $\sigma$ of a weighted sum) and reference the symptom-weight / Bernoulli comparison chart.
- **40–60s (~45 words) — Results:** Open the 130-record locked test set, report the jump in $\log_{10}$ likelihood score from `-37.42` (baseline) to `-12.89` (`89.2%` accuracy), and note calibration (`7.2 pp` average gap, slightly underconfident on test).
- **File specs:** MP4, WebM, or MOV; `≤ 60` seconds; `≤ 250 MB`.

### Target Deliverable 3: Two-Page PDF Writeup (At most 2 pages, ≥ 11 pt font)
Must follow these exact headings from `writeup/WRITEUP-TEMPLATE.md`:
1. **The question** (1 paragraph, who cares, and the pre-data guess)
2. **The data** (exact source, size, split, and what was left out and why)
3. **The model** (probabilistic story step by step, parameters in words, and how parameters were found)
4. **The test** (locked test set size, how it stayed untouched, and when it was opened)
5. **Results** (1–2 figures with captions telling what to see, plus numbers with units)
6. **How sure are you?** (uncertainty, calibration average gap, what would change your mind, and whether your initial guess was right)
7. **Sources** (dataset, license, and honest AI disclosure)

---

## 2. Project Core Facts (Verified from Code & Data)

### Question & Guess Before Looking
- **Question:** Which everyday symptoms most strongly shift the probability of early-stage diabetes?
- **Who cares:** People noticing early symptoms and clinicians deciding when to prioritize blood-glucose testing.
- **Guess before looking:** Excessive thirst (*Polydipsia*) or frequent urination (*Polyuria*) shifts the probability of early-stage diabetes the most.

### Dataset & Locked Split
- **Dataset:** Early Stage Diabetes Risk Prediction Dataset (UCI Machine Learning Repository #529), collected via direct questionnaires from patients at Sylhet Diabetes Hospital in Sylhet, Bangladesh.
- **License:** CC BY 4.0.
- **URL:** `https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset`
- **Total rows:** `520` patient questionnaires, each with `14` binary (`Yes`/`No`) everyday symptoms and a `Positive`/`Negative` diagnosis label.
- **What was excluded from the model:** `Age` and `Gender` columns were kept out of the symptom models so the analysis focuses strictly on everyday self-reported symptoms (`14` binary features).
- **Train / Locked Test Split:** Deterministic Fisher-Yates shuffle with fixed seed `2026`, split 75% / 25% before fitting any parameters:
  - **Training set:** `390` records (`239` positive = `61.3%`, `151` negative = `38.7%`).
  - **Locked test set:** `130` records (`81` positive = `62.3%`, `49` negative = `37.7%`), kept untouched until Section 4.

---

## 3. Models, Stories & Fitted Parameters (Training Set Only, n = 390)

### Model 0: Constant Baseline Bernoulli
- **Story:** Every patient's diagnosis is a coin flip with one shared parameter equal to the training positive rate ($\theta = 61.3\%$).
- **Parameters:** `1` parameter (`0.612821`).
- **Training score ($\log_{10}$ likelihood):** `-113.05`.
- **Training accuracy ($\ge 50\%$):** `61.3%`.

### Model 1: Single-Symptom Bernoulli (One Symptom at a Time)
- **Story:** Each patient's diagnosis is a coin flip whose chance of being positive is parameter **$\theta_1$** when the symptom is present (`Yes`) and parameter **$\theta_0$** when the symptom is absent (`No`) (`2` parameters per symptom, set to the training positive proportions in each group).

| Symptom | $\theta_1$ (Yes) | $\theta_0$ (No) | Shift ($\theta_1 - \theta_0$) | Train Score ($\log_{10}$) | Gain vs. Baseline |
| --- | --- | --- | --- | --- | --- |
| Excessive thirst (Polydipsia) | 96.6% (170/176) | 32.2% (69/214) | +64.3 pp | -69.79 | +43.26 |
| Frequent urination (Polyuria) | 93.8% (181/193) | 29.4% (58/197) | +64.3 pp | -71.37 | +41.68 |
| Partial muscle weakness (paresis) | 86.3% (151/175) | 40.9% (88/215) | +45.4 pp | -93.56 | +19.49 |
| Sudden weight loss | 86.2% (144/167) | 42.6% (95/223) | +43.6 pp | -95.14 | +17.92 |
| Excessive hunger (Polyphagia) | 79.8% (142/178) | 45.8% (97/212) | +34.0 pp | -102.41 | +10.64 |
| Hair loss (Alopecia) | 40.9% (56/137) | 72.3% (183/253) | -31.5 pp | -105.05 | +8.00 |
| Irritability | 86.0% (80/93) | 53.5% (159/297) | +32.5 pp | -105.42 | +7.63 |
| Visual blurring | 75.4% (132/175) | 49.8% (107/215) | +25.7 pp | -107.10 | +5.96 |
| Weakness | 70.2% (167/238) | 47.4% (72/152) | +22.8 pp | -108.66 | +4.40 |
| Muscle stiffness | 69.8% (104/149) | 56.0% (135/241) | +13.8 pp | -111.43 | +1.63 |
| Itching | 57.1% (108/189) | 65.2% (131/201) | -8.0 pp | -112.48 | +0.58 |
| Genital thrush | 68.2% (60/88) | 59.3% (179/302) | +8.9 pp | -112.55 | +0.50 |
| Obesity | 68.5% (50/73) | 59.6% (189/317) | +8.9 pp | -112.62 | +0.44 |
| Delayed healing | 62.8% (118/188) | 59.9% (121/202) | +2.9 pp | -112.98 | +0.07 |

- Best single-symptom Bernoulli on training data: **Excessive thirst (Polydipsia)** (`score = -69.79`, `80.8%` training accuracy).

### Model 2: Combined Logistic Regression ($\sigma$ of a Weighted Sum)
- **Story:** Start from a baseline parameter **$w_0 = -1.4006$**, add a weight parameter **$w_i$** for each of the `14` symptoms that is present (`15` parameters total), and pass the weighted sum $z = w_0 + \sum_i w_i x_i$ through the sigmoid function $\sigma(z) = 1 / (1 + e^{-z})$.
- **How parameters were found:** Climbed the training log-likelihood score via gradient ascent (`15,000` steps, learning rate `0.01`, with tiny L2 regularization `0.001` for numerical stability on `390` binary rows).
- **Training score ($\log_{10}$ likelihood):** `-44.56` (`+68.50` over baseline).
- **Training accuracy ($\ge 50\%$):** `85.1%`.
- **Interactive example:** With only *Polydipsia* (`+2.4604`) and *Polyuria* (`+2.4205`) present, $z = -1.4006 + 2.4604 + 2.4205 = 3.4803$, giving $\sigma(3.4803) = 97.0\%$ predicted probability.

| Symptom | Fitted Weight ($w_i$) |
| --- | --- |
| Excessive thirst (Polydipsia) | +2.4604 |
| Frequent urination (Polyuria) | +2.4205 |
| Itching | -1.1625 |
| Partial muscle weakness (paresis) | +0.9881 |
| Irritability | +0.9841 |
| Hair loss (Alopecia) | -0.9442 |
| Sudden weight loss | +0.7485 |
| Genital thrush | +0.7189 |
| Excessive hunger (Polyphagia) | +0.5973 |
| Visual blurring | +0.5788 |
| Muscle stiffness | -0.5599 |
| Weakness | +0.4794 |
| Delayed healing | -0.4070 |
| Obesity | -0.3732 |

*Why some weights are negative:* Holding the other symptoms fixed, symptoms such as *Itching* (`-1.16`) and *Alopecia* (`-0.94`) occurred more often in negative survey respondents who lacked thirst or frequent urination.

---

## 4. Calibration & Locked Test Set Results

### Training Calibration (Logistic Regression, n = 390)
- **Verdict:** **calibrated**
- **Average gap:** `3.0` percentage points.
- **Bins:**
  - `0–20%` (`104` rows): predicted `10.6%`, actual `8.7%`, gap `2.0 pp`
  - `20–40%` (`34` rows): predicted `31.0%`, actual `29.4%`, gap `1.6 pp`
  - `40–60%` (`47` rows): predicted `48.1%`, actual `40.4%`, gap `7.7 pp`
  - `60–80%` (`14` rows): predicted `71.6%`, actual `92.9%`, gap `21.3 pp`
  - `80–100%` (`191` rows): predicted `97.0%`, actual `98.4%`, gap `1.4 pp`

### Locked Test Set Results (Opened Once, n = 130; 81 positive = 62.3%)

| Model (Parameters Fitted on Training Set Only) | Test Score ($\log_{10}$) | Test Accuracy ($\ge 50\%$) |
| --- | --- | --- |
| Baseline constant Bernoulli (`61.3%`) | -37.42 | 62.3% |
| Single-symptom Bernoulli: Excessive thirst (Polydipsia) | -24.49 | 78.5% |
| Single-symptom Bernoulli: Frequent urination (Polyuria) | -22.40 | 83.1% |
| Single-symptom Bernoulli: Partial muscle weakness (paresis) | -34.42 | 63.1% |
| **Combined logistic regression (14 symptoms)** | **-12.89** | **89.2%** |

### Test Calibration (Logistic Regression, n = 130)
- **Verdict:** **underconfident**
- **Average gap:** `7.2` percentage points (predictions stay slightly closer to 50% than actual outcomes on the high and low ends).
- **Bins:**
  - `0–20%` (`36` rows): predicted `15.0%`, actual `8.3%`, gap `6.6 pp`
  - `20–40%` (`11` rows): predicted `30.8%`, actual `9.1%`, gap `21.7 pp`
  - `40–60%` (`11` rows): predicted `46.3%`, actual `54.5%`, gap `8.2 pp`
  - `60–80%` (`4` rows): predicted `65.9%`, actual `75.0%`, gap `9.1 pp`
  - `80–100%` (`68` rows): predicted `95.1%`, actual `100.0%`, gap `4.9 pp`

### Answer & Uncertainty
- **Was the initial guess right?** Yes: *Polydipsia* (excessive thirst) and *Polyuria* (frequent urination) were the two strongest single predictors (`+64.3 pp` shift each in training; top two test scores `-24.49` and `-22.40`) and had the largest positive weights (`+2.46` and `+2.42`) in logistic regression. Combining all 14 symptoms improved the test score further to `-12.89` (`89.2%` accuracy).
- **What limits certainty / what would change our mind:**
  1. **Cohort bias:** The dataset comes from Sylhet Diabetes Hospital questionnaires where `61.3%` of training cases are positive—much higher than general-population prevalence—so predicted probabilities do not directly generalize to screening healthy populations without adjusting the baseline rate.
  2. **Small sample in middle bins:** Only `4` test patients fell in the `60–80%` predicted bin and `11` each in `20–40%` and `40–60%`.
  3. **Self-reported binary symptoms:** Survey answers are binary (`Yes`/`No`) without severity or lab measurements; adding a larger external primary-care cohort or glucose lab tests would recalibrate the baseline and weights.

---

## 5. Sources & AI Disclosure

- **Data source:** Early Stage Diabetes Risk Prediction Dataset (UCI Machine Learning Repository #529), `https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset`, License: `CC BY 4.0`.
- **AI disclosure (from `AI-NOTES.md`):** Student chose the question, pre-data guess, dataset, Bernoulli + logistic regression model framing, and 25% locked test split; AI coding assistant helped write `tools/prepare_data.mjs` (data splitting and parameter fitting), `app/diabetesHelpers.ts` (likelihood, prediction, calibration calculations), `app/App.tsx` / `app/App.css` (React UI and Recharts charts), and documentation in `SOURCES.md` and `AI-NOTES.md`.
