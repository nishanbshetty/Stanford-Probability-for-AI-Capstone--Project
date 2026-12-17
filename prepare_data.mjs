#!/usr/bin/env node
// Splits UCI #529 Early Stage Diabetes Risk Prediction data into a 75% training
// set (390 rows) and a 25% locked test set (130 rows), and fits the Bernoulli
// and logistic regression models strictly on the training set.
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';

const CSV_PATH = resolve('data-raw/diabetes_data_upload.csv');
const TRAIN_OUT = resolve('app/diabetes-train.json');
const TEST_OUT = resolve('app/diabetes-test.json');
const MODEL_OUT = resolve('app/diabetes-model.json');

const SYMPTOMS = [
  {key: 'polyuria', col: 'Polyuria', label: 'Frequent urination (Polyuria)'},
  {key: 'polydipsia', col: 'Polydipsia', label: 'Excessive thirst (Polydipsia)'},
  {key: 'suddenWeightLoss', col: 'sudden weight loss', label: 'Sudden weight loss'},
  {key: 'weakness', col: 'weakness', label: 'Weakness'},
  {key: 'polyphagia', col: 'Polyphagia', label: 'Excessive hunger (Polyphagia)'},
  {key: 'genitalThrush', col: 'Genital thrush', label: 'Genital thrush'},
  {key: 'visualBlurring', col: 'visual blurring', label: 'Visual blurring'},
  {key: 'itching', col: 'Itching', label: 'Itching'},
  {key: 'irritability', col: 'Irritability', label: 'Irritability'},
  {key: 'delayedHealing', col: 'delayed healing', label: 'Delayed healing'},
  {key: 'partialParesis', col: 'partial paresis', label: 'Partial muscle weakness (paresis)'},
  {key: 'muscleStiffness', col: 'muscle stiffness', label: 'Muscle stiffness'},
  {key: 'alopecia', col: 'Alopecia', label: 'Hair loss (Alopecia)'},
  {key: 'obesity', col: 'Obesity', label: 'Obesity'},
];

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sigmoid(z) {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function log10Likelihood(probs, ys) {
  const eps = 1e-12;
  let total = 0;
  for (let i = 0; i < ys.length; i++) {
    const p = Math.min(1 - eps, Math.max(eps, probs[i]));
    total += ys[i] === 1 ? Math.log10(p) : Math.log10(1 - p);
  }
  return total;
}

const rawLines = readFileSync(CSV_PATH, 'utf8')
  .trim()
  .split(/\r?\n/);
const header = rawLines[0].split(',').map(s => s.trim());

const rows = rawLines.slice(1).map((line, idx) => {
  const parts = line.split(',').map(s => s.trim());
  if (parts.length !== header.length) {
    throw new Error(`Row ${idx + 2} has ${parts.length} columns, expected ${header.length}`);
  }
  const obj = {};
  header.forEach((h, i) => {
    obj[h] = parts[i];
  });
  const symptoms = {};
  for (const s of SYMPTOMS) {
    const val = obj[s.col];
    if (val !== 'Yes' && val !== 'No') {
      throw new Error(`Unexpected value ${val} for ${s.col} at row ${idx + 2}`);
    }
    symptoms[s.key] = val === 'Yes' ? 1 : 0;
  }
  const label = obj.class === 'Positive' ? 1 : obj.class === 'Negative' ? 0 : null;
  if (label === null) throw new Error(`Unexpected class ${obj.class} at row ${idx + 2}`);
  return {
    id: idx + 1,
    age: Number(obj.Age),
    gender: obj.Gender,
    positive: label,
    ...symptoms,
  };
});

// Deterministic Fisher-Yates shuffle with fixed seed 2026
const rng = mulberry32(2026);
const shuffled = [...rows];
for (let i = shuffled.length - 1; i > 0; i--) {
  const j = Math.floor(rng() * (i + 1));
  [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
}

const trainCount = Math.round(shuffled.length * 0.75); // 390
const train = shuffled.slice(0, trainCount);
const test = shuffled.slice(trainCount); // 130 locked away

writeFileSync(TRAIN_OUT, JSON.stringify(train, null, 2) + '\n');
writeFileSync(TEST_OUT, JSON.stringify(test, null, 2) + '\n');

// --- Fit ONLY on train (390 rows) ---
const nTrain = train.length;
const trainPos = train.filter(r => r.positive === 1).length;
const baseRate = trainPos / nTrain;
const baseScore = log10Likelihood(train.map(() => baseRate), train.map(r => r.positive));

const bernoulliSymptoms = SYMPTOMS.map(s => {
  let nYes = 0, posYes = 0, nNo = 0, posNo = 0;
  for (const r of train) {
    if (r[s.key] === 1) {
      nYes++;
      if (r.positive === 1) posYes++;
    } else {
      nNo++;
      if (r.positive === 1) posNo++;
    }
  }
  // MLE on training set
  const theta1 = posYes / nYes;
  const theta0 = posNo / nNo;
  const probs = train.map(r => (r[s.key] === 1 ? theta1 : theta0));
  const score = log10Likelihood(probs, train.map(r => r.positive));
  return {
    key: s.key,
    label: s.label,
    nYes,
    posYes,
    nNo,
    posNo,
    theta1,
    theta0,
    shift: theta1 - theta0,
    trainScore: score,
    gainOverBase: score - baseScore,
  };
}).sort((a, b) => b.trainScore - a.trainScore);

// Logistic regression: p = sigmoid(w0 + sum_k w_k * x_k)
// Climb the log-likelihood score on training data (with tiny L2 penalty 1e-4 only to keep weights finite if nearly separable).
const d = SYMPTOMS.length;
let w0 = 0;
const w = new Array(d).fill(0);
const lr = 0.01;
const l2 = 1e-3; // small regularization for numerical stability on 390 binary rows
const ys = train.map(r => r.positive);

for (let iter = 0; iter < 15000; iter++) {
  let g0 = 0;
  const g = new Array(d).fill(0);
  for (let i = 0; i < nTrain; i++) {
    const r = train[i];
    let z = w0;
    for (let k = 0; k < d; k++) z += w[k] * r[SYMPTOMS[k].key];
    const p = sigmoid(z);
    const err = ys[i] - p;
    g0 += err;
    for (let k = 0; k < d; k++) g[k] += err * r[SYMPTOMS[k].key];
  }
  w0 += (lr / nTrain) * g0;
  for (let k = 0; k < d; k++) {
    w[k] += (lr / nTrain) * (g[k] - l2 * w[k]);
  }
}

const logisticTrainProbs = train.map(r => {
  let z = w0;
  for (let k = 0; k < d; k++) z += w[k] * r[SYMPTOMS[k].key];
  return sigmoid(z);
});
const logisticTrainScore = log10Likelihood(logisticTrainProbs, ys);

const weights = SYMPTOMS.map((s, k) => ({
  key: s.key,
  label: s.label,
  weight: Number(w[k].toFixed(4)),
})).sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));

const model = {
  seed: 2026,
  totalRecords: rows.length,
  trainRecords: nTrain,
  testRecords: test.length,
  baseRate: Number(baseRate.toFixed(6)),
  baseTrainScore: Number(baseScore.toFixed(4)),
  logisticIntercept: Number(w0.toFixed(4)),
  logisticL2: l2,
  logisticTrainScore: Number(logisticTrainScore.toFixed(4)),
  symptoms: SYMPTOMS,
  bernoulliSymptoms,
  logisticWeights: weights,
};

writeFileSync(MODEL_OUT, JSON.stringify(model, null, 2) + '\n');

console.log(`Total rows: ${rows.length} (train: ${train.length}, locked test: ${test.length})`);
console.log(`Train positive rate (baseline): ${(baseRate * 100).toFixed(1)}%, train score: ${baseScore.toFixed(2)}`);
console.log('Top 5 single-symptom Bernoulli models (by train log10 likelihood score):');
for (const b of bernoulliSymptoms.slice(0, 5)) {
  console.log(`  ${b.label}: P(+|Yes)=${(b.theta1 * 100).toFixed(1)}%, P(+|No)=${(b.theta0 * 100).toFixed(1)}%, shift=${(b.shift * 100).toFixed(1)}pp, score=${b.trainScore.toFixed(2)} (+${b.gainOverBase.toFixed(2)})`);
}
console.log(`Combined Logistic Regression train score: ${logisticTrainScore.toFixed(2)} (+${(logisticTrainScore - baseScore).toFixed(2)} over baseline)`);
console.log('Top 5 logistic regression weights:');
for (const lw of weights.slice(0, 5)) {
  console.log(`  ${lw.label}: ${lw.weight > 0 ? '+' : ''}${lw.weight}`);
}
