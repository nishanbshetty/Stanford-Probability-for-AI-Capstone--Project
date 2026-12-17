# Sources

List every dataset and outside source here: its name, where you got it (a
link), and its license. Your agent should add to this as you go.

| Data | Where it came from | License |
| --- | --- | --- |
| `data-raw/diabetes_data_upload.csv`, `data-raw/early-stage-diabetes.zip` | [Early Stage Diabetes Risk Prediction Dataset (UCI #529)](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset), collected via questionnaires at Sylhet Diabetes Hospital, Bangladesh | CC BY 4.0 |
| `app/diabetes-train.json`, `app/diabetes-test.json` | 75% / 25% deterministic split (seed `2026`, 390 train / 130 test rows) generated from `data-raw/diabetes_data_upload.csv` by `tools/prepare_data.mjs` | CC BY 4.0 (derived from UCI #529) |
| `app/diabetes-model.json` | Bernoulli and logistic regression parameters fitted strictly on `app/diabetes-train.json` by `tools/prepare_data.mjs` | CC BY 4.0 (derived from UCI #529) |
