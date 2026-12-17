
# What it does
This is an interactive final project for Probability for AI. It studies whether everyday symptoms can predict early-stage diabetes using UCI dataset #529.

The app demonstrates three probabilistic approaches:

A constant baseline Bernoulli model.
A separate Bernoulli model for each symptom.
A 14-symptom logistic regression model.
It also contains a deterministic 75%/25% train/test split, interactive symptom selection, score and accuracy comparisons, and calibration analysis. The 130-record test set remains visually locked until the user opens it.

# Organization
App.tsx — Main React interface and most of the app logic.
App.css — Styling for the full page.
diabetesHelpers.ts — Probability helpers: sigmoid, log-likelihood score, predictions, and calibration.
diabetes-model.json — Fitted logistic and Bernoulli parameters.
diabetes-train.json / diabetes-test.json — Pre-split data records.
prepare_data.mjs — Generates the split and fits the model parameters.
diabetes_data_upload.csv / early-stage-diabetes.zip — Source data.
SOURCES.md — Dataset provenance and license.
AI-NOTES.md — Research decisions and an AI-use record.
PROMPT.md / NOTEBOOKLM-SOURCE.md — Project prompt and supporting source material.
AGENTS.md / AI-POLICY.md — Repository-specific instructions and AI disclosure policy.
package.json — Vite/React dependencies and development commands.
Main entry points
For the local preview:

index.html loads /dev/main.tsx.
main.tsx mounts App.tsx.
App.tsx is the actual application entry point.

# For data preparation:

prepare_data.mjs is the standalone entry point for parsing the CSV, splitting rows, fitting models, and writing JSON data.
Short reading path
AI-NOTES.md — Understand the student’s question, guess, model choices, and test-set decision.
prepare_data.mjs — Follow the data split and model-fitting logic.
diabetesHelpers.ts — Learn how predictions and calibration are calculated.
App.tsx — Trace the page sections, state, charts, and locked-test behavior.
App.css — Review layout and accessibility-related styling.
SOURCES.md — Verify the dataset and license.
