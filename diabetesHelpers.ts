export interface SymptomDef {
  key: string;
  col: string;
  label: string;
}

export interface DiabetesRecord {
  id: number;
  age: number;
  gender: string;
  positive: number;
  [key: string]: number | string;
}

export interface BernoulliResult {
  key: string;
  label: string;
  nYes: number;
  posYes: number;
  nNo: number;
  posNo: number;
  theta1: number;
  theta0: number;
  shift: number;
  trainScore: number;
  gainOverBase: number;
}

export interface LogisticWeight {
  key: string;
  label: string;
  weight: number;
}

export interface DiabetesModel {
  seed: number;
  totalRecords: number;
  trainRecords: number;
  testRecords: number;
  baseRate: number;
  baseTrainScore: number;
  logisticIntercept: number;
  logisticL2: number;
  logisticTrainScore: number;
  symptoms: SymptomDef[];
  bernoulliSymptoms: BernoulliResult[];
  logisticWeights: LogisticWeight[];
}

export interface CalibrationBin {
  binLabel: string;
  count: number;
  avgPredPct: number;
  actualPct: number;
  gapPct: number;
}

export interface CalibrationSummary {
  bins: CalibrationBin[];
  averageGapPct: number;
  verdict: 'calibrated' | 'overconfident' | 'underconfident';
  verdictReason: string;
}

export function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export function log10Likelihood(probs: number[], ys: number[]): number {
  const eps = 1e-12;
  let total = 0;
  for (let i = 0; i < ys.length; i++) {
    const p = Math.min(1 - eps, Math.max(eps, probs[i]));
    total += ys[i] === 1 ? Math.log10(p) : Math.log10(1 - p);
  }
  return total;
}

export function predictLogisticRecord(
  record: DiabetesRecord,
  model: DiabetesModel,
): number {
  let z = model.logisticIntercept;
  for (const lw of model.logisticWeights) {
    const val = Number(record[lw.key] ?? 0);
    z += lw.weight * val;
  }
  return sigmoid(z);
}

export function evaluateBernoulliOnSet(
  records: DiabetesRecord[],
  symptom: BernoulliResult,
): {score: number; correct: number} {
  const probs = records.map(r => (Number(r[symptom.key]) === 1 ? symptom.theta1 : symptom.theta0));
  const ys = records.map(r => r.positive);
  let correct = 0;
  for (let i = 0; i < records.length; i++) {
    if ((probs[i] >= 0.5 ? 1 : 0) === ys[i]) correct++;
  }
  return {score: log10Likelihood(probs, ys), correct};
}

export function computeCalibration(probs: number[], ys: number[]): CalibrationSummary {
  const edges = [0, 0.2, 0.4, 0.6, 0.8, 1.0001];
  const labels = ['0–20%', '20–40%', '40–60%', '60–80%', '80–100%'];
  const bins: CalibrationBin[] = [];
  let weightedGap = 0;
  let confidenceSum = 0;
  let confidenceCount = 0;
  const n = probs.length;

  for (let b = 0; b < 5; b++) {
    let count = 0;
    let sumPred = 0;
    let sumActual = 0;
    for (let i = 0; i < n; i++) {
      if (probs[i] >= edges[b] && probs[i] < edges[b + 1]) {
        count++;
        sumPred += probs[i];
        sumActual += ys[i];
      }
    }
    if (count > 0) {
      const avgPred = sumPred / count;
      const actual = sumActual / count;
      const gap = Math.abs(avgPred - actual);
      weightedGap += (count / n) * gap;

      // Positive value means predicted probabilities are pushed further from 0.5 than actual rates.
      const signFromHalf = avgPred >= 0.5 ? avgPred - actual : actual - avgPred;
      confidenceSum += count * signFromHalf;
      confidenceCount += count;

      bins.push({
        binLabel: labels[b],
        count,
        avgPredPct: Number((avgPred * 100).toFixed(1)),
        actualPct: Number((actual * 100).toFixed(1)),
        gapPct: Number((gap * 100).toFixed(1)),
      });
    }
  }

  const averageGapPct = Number((weightedGap * 100).toFixed(1));
  const avgExtremity = confidenceCount > 0 ? confidenceSum / confidenceCount : 0;

  let verdict: CalibrationSummary['verdict'] = 'calibrated';
  let verdictReason = `Average gap is ${averageGapPct} percentage points, so predicted chances closely match observed outcomes.`;

  if (averageGapPct >= 5) {
    if (avgExtremity > 0.01) {
      verdict = 'overconfident';
      verdictReason = `Average gap is ${averageGapPct} percentage points, with predictions pushed closer to 0% or 100% than actual outcomes.`;
    } else if (avgExtremity < -0.01) {
      verdict = 'underconfident';
      verdictReason = `Average gap is ${averageGapPct} percentage points, with predictions staying closer to 50% than actual outcomes.`;
    }
  }

  return {bins, averageGapPct, verdict, verdictReason};
}
