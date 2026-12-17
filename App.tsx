import './App.css';
import {useMemo, useState} from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import rawModel from './diabetes-model.json';
import rawTrain from './diabetes-train.json';
import rawTest from './diabetes-test.json';
import {
  type CalibrationBin,
  computeCalibration,
  type DiabetesModel,
  type DiabetesRecord,
  evaluateBernoulliOnSet,
  log10Likelihood,
  predictLogisticRecord,
  sigmoid,
} from './diabetesHelpers';

const TOOLTIP_TEXT_STYLE = {fontSize: 16};

interface CalibrationChartProps {
  bins: CalibrationBin[];
  actualStroke: string;
  ariaLabel: string;
}

/** Shared line chart comparing predicted vs. actual positive rate across probability bins. */
function CalibrationChart({bins, actualStroke, ariaLabel}: CalibrationChartProps) {
  return (
    <div className="pai-chart-wrap-short" role="img" aria-label={ariaLabel}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={bins} margin={{top: 12, right: 24, bottom: 24, left: 16}}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="binLabel" tick={{fontSize: 16, fill: '#0f172a'}} />
          <YAxis domain={[0, 100]} unit="%" tick={{fontSize: 16, fill: '#0f172a'}} />
          <Tooltip contentStyle={TOOLTIP_TEXT_STYLE} labelStyle={TOOLTIP_TEXT_STYLE} />
          <Legend wrapperStyle={{fontSize: 16}} />
          <Line
            type="monotone"
            dataKey="avgPredPct"
            name="Predicted %"
            stroke="#64748b"
            strokeWidth={2}
            strokeDasharray="6 4"
          />
          <Line
            type="monotone"
            dataKey="actualPct"
            name="Actual positive %"
            stroke={actualStroke}
            strokeWidth={3}
            dot={{r: 5}}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

function formatSignedWeight(weight: number): string {
  return `${weight >= 0 ? '+' : '−'}${Math.abs(weight).toFixed(2)}`;
}

const model = rawModel as DiabetesModel;
const trainRecords = rawTrain as DiabetesRecord[];
const testRecords = rawTest as DiabetesRecord[];

const SHORT_NAMES: Record<string, string> = {
  polydipsia: 'Excessive thirst',
  polyuria: 'Frequent urination',
  partialParesis: 'Partial weakness',
  suddenWeightLoss: 'Sudden weight loss',
  polyphagia: 'Excessive hunger',
  irritability: 'Irritability',
  alopecia: 'Hair loss',
  visualBlurring: 'Visual blurring',
  weakness: 'Weakness',
  genitalThrush: 'Genital thrush',
  obesity: 'Obesity',
  muscleStiffness: 'Muscle stiffness',
  delayedHealing: 'Delayed healing',
  itching: 'Itching',
};

export default function App() {
  const [selectedSymptomKey, setSelectedSymptomKey] = useState<string>(
    model.bernoulliSymptoms[0].key,
  );
  const [activeSymptoms, setActiveSymptoms] = useState<Record<string, boolean>>({
    polydipsia: true,
    polyuria: true,
  });
  const [testOpened, setTestOpened] = useState<boolean>(false);

  const selectedBernoulli = useMemo(
    () =>
      model.bernoulliSymptoms.find(s => s.key === selectedSymptomKey) ??
      model.bernoulliSymptoms[0],
    [selectedSymptomKey],
  );

  const bernoulliChartData = useMemo(
    () =>
      model.bernoulliSymptoms.map(s => ({
        name: SHORT_NAMES[s.key] ?? s.label,
        withSymptom: Number((s.theta1 * 100).toFixed(1)),
        withoutSymptom: Number((s.theta0 * 100).toFixed(1)),
      })),
    [],
  );

  const weightChartData = useMemo(
    () =>
      model.logisticWeights.map(w => ({
        name: SHORT_NAMES[w.key] ?? w.label,
        weight: Number(w.weight.toFixed(2)),
      })),
    [],
  );

  const weightByKey = useMemo(() => {
    const map: Record<string, number> = {};
    for (const lw of model.logisticWeights) {
      map[lw.key] = lw.weight;
    }
    return map;
  }, []);

  const interactivePrediction = useMemo(() => {
    let z = model.logisticIntercept;
    const contributions: {label: string; weight: number}[] = [];
    for (const lw of model.logisticWeights) {
      if (activeSymptoms[lw.key]) {
        z += lw.weight;
        contributions.push({label: lw.label, weight: lw.weight});
      }
    }
    return {
      z,
      probability: sigmoid(z),
      contributions,
    };
  }, [activeSymptoms]);

  const trainEvaluation = useMemo(() => {
    const ys = trainRecords.map(r => r.positive);
    const logisticProbs = trainRecords.map(r => predictLogisticRecord(r, model));
    const calibration = computeCalibration(logisticProbs, ys);
    const bestBernoulli = model.bernoulliSymptoms[0];
    const baseCorrect = ys.filter(y => (model.baseRate >= 0.5 ? 1 : 0) === y).length;
    const bernoulliEval = evaluateBernoulliOnSet(trainRecords, bestBernoulli);
    const logisticCorrect = logisticProbs.filter(
      (p, idx) => (p >= 0.5 ? 1 : 0) === ys[idx],
    ).length;

    return {
      calibration,
      baseAccuracy: (baseCorrect / trainRecords.length) * 100,
      bernoulliAccuracy: (bernoulliEval.correct / trainRecords.length) * 100,
      logisticAccuracy: (logisticCorrect / trainRecords.length) * 100,
    };
  }, []);

  const testEvaluation = useMemo(() => {
    const ys = testRecords.map(r => r.positive);
    const baseProbs = testRecords.map(() => model.baseRate);
    const baseScore = log10Likelihood(baseProbs, ys);
    const baseCorrect = ys.filter(y => (model.baseRate >= 0.5 ? 1 : 0) === y).length;

    const topSymptoms = model.bernoulliSymptoms.slice(0, 3).map(sym => {
      const ev = evaluateBernoulliOnSet(testRecords, sym);
      return {
        symptom: sym,
        testScore: ev.score,
        testAccuracy: (ev.correct / testRecords.length) * 100,
      };
    });

    const logisticProbs = testRecords.map(r => predictLogisticRecord(r, model));
    const logisticScore = log10Likelihood(logisticProbs, ys);
    const logisticCorrect = logisticProbs.filter(
      (p, idx) => (p >= 0.5 ? 1 : 0) === ys[idx],
    ).length;
    const calibration = computeCalibration(logisticProbs, ys);

    return {
      positiveCount: ys.filter(y => y === 1).length,
      baseScore,
      baseAccuracy: (baseCorrect / testRecords.length) * 100,
      topSymptoms,
      logisticScore,
      logisticAccuracy: (logisticCorrect / testRecords.length) * 100,
      calibration,
    };
  }, []);

  function toggleSymptom(key: string) {
    setActiveSymptoms(prev => ({...prev, [key]: !prev[key]}));
  }

  return (
    <div className="pai-page">
      <main className="pai-container">
        <header className="pai-hero">
          <p className="pai-eyebrow">Probability for AI · Final Project</p>
          <h1 className="pai-title">
            Which Everyday Symptoms Most Strongly Shift the Probability of Early-Stage Diabetes?
          </h1>
          <p className="pai-lead">
            This project studies <strong>{model.totalRecords} symptom questionnaires</strong> from
            the UCI Early Stage Diabetes Risk Prediction dataset. Before inspecting any outcomes,
            we split the data with fixed seed {model.seed} into{' '}
            <strong>{model.trainRecords} training records (75%)</strong> and a{' '}
            <strong>{model.testRecords}-record locked test set (25%)</strong>.
          </p>
          <div className="pai-guess-box">
            <strong>Guess before looking:</strong> Excessive thirst (<em>Polydipsia</em>) or
            frequent urination (<em>Polyuria</em>) shifts the probability of early-stage diabetes
            the most.
          </div>
          <div className="pai-stats-row">
            <div className="pai-stat-card">
              <p className="pai-stat-label">Training records</p>
              <p className="pai-stat-value">{model.trainRecords}</p>
            </div>
            <div className="pai-stat-card">
              <p className="pai-stat-label">Baseline positive rate (train)</p>
              <p className="pai-stat-value">{(model.baseRate * 100).toFixed(1)}%</p>
            </div>
            <div className="pai-stat-card">
              <p className="pai-stat-label">Locked test records</p>
              <p className="pai-stat-value">{model.testRecords}</p>
            </div>
          </div>
        </header>

        <section className="pai-section" aria-labelledby="bernoulli-heading">
          <h2 id="bernoulli-heading">1. Single-Symptom Bernoulli Model (Training Set)</h2>
          <p>
            <strong>Probabilistic story:</strong> Each patient&apos;s diagnosis is a coin flip
            whose chance of being positive is parameter <strong>θ₁</strong> when the symptom is
            present and parameter <strong>θ₀</strong> when the symptom is absent (2 parameters per
            symptom). If we ignore all symptoms and guess the constant training baseline (
            {(model.baseRate * 100).toFixed(1)}%), the training score (log₁₀ likelihood) is{' '}
            <strong>{model.baseTrainScore.toFixed(2)}</strong>.
          </p>

          <div className="pai-controls">
            <label htmlFor="symptom-select">
              <strong>Inspect one symptom&apos;s Bernoulli parameters:</strong>
            </label>
            <br />
            <select
              id="symptom-select"
              className="pai-select"
              value={selectedSymptomKey}
              onChange={e => setSelectedSymptomKey(e.target.value)}
            >
              {model.bernoulliSymptoms.map(s => (
                <option key={s.key} value={s.key}>
                  {s.label} (score {s.trainScore.toFixed(2)})
                </option>
              ))}
            </select>
          </div>

          <div className="pai-stats-row">
            <div className="pai-stat-card">
              <p className="pai-stat-label">With symptom (θ₁)</p>
              <p className="pai-stat-value">
                {(selectedBernoulli.theta1 * 100).toFixed(1)}%
              </p>
              <p className="pai-stat-label">
                {selectedBernoulli.posYes} of {selectedBernoulli.nYes} positive
              </p>
            </div>
            <div className="pai-stat-card">
              <p className="pai-stat-label">Without symptom (θ₀)</p>
              <p className="pai-stat-value">
                {(selectedBernoulli.theta0 * 100).toFixed(1)}%
              </p>
              <p className="pai-stat-label">
                {selectedBernoulli.posNo} of {selectedBernoulli.nNo} positive
              </p>
            </div>
            <div className="pai-stat-card">
              <p className="pai-stat-label">Probability shift (θ₁ − θ₀)</p>
              <p className="pai-stat-value">
                {selectedBernoulli.shift >= 0 ? '+' : ''}
                {(selectedBernoulli.shift * 100).toFixed(1)} pp
              </p>
              <p className="pai-stat-label">
                Train score: {selectedBernoulli.trainScore.toFixed(2)} (
                {selectedBernoulli.gainOverBase >= 0 ? '+' : ''}
                {selectedBernoulli.gainOverBase.toFixed(2)} vs. baseline)
              </p>
            </div>
          </div>

          <div
            className="pai-chart-wrap"
            role="img"
            aria-label="Bar chart comparing early-stage diabetes positive rate with and without each of the 14 symptoms on the training set"
          >
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={bernoulliChartData}
                layout="vertical"
                margin={{top: 8, right: 24, bottom: 24, left: 16}}
              >
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis
                  type="number"
                  domain={[0, 100]}
                  unit="%"
                  tick={{fontSize: 16, fill: '#0f172a'}}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={175}
                  tick={{fontSize: 16, fill: '#0f172a'}}
                />
                <Tooltip contentStyle={TOOLTIP_TEXT_STYLE} labelStyle={TOOLTIP_TEXT_STYLE} />
                <Legend wrapperStyle={{fontSize: 16}} />
                <Bar dataKey="withSymptom" name="With symptom (θ₁ %)" fill="#0f766e" />
                <Bar dataKey="withoutSymptom" name="Without symptom (θ₀ %)" fill="#64748b" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p>
            On the training data, <strong>Excessive thirst (Polydipsia)</strong> gives the highest
            single-symptom score ({model.bernoulliSymptoms[0].trainScore.toFixed(2)}, θ₁ ={' '}
            {(model.bernoulliSymptoms[0].theta1 * 100).toFixed(1)}% vs. θ₀ ={' '}
            {(model.bernoulliSymptoms[0].theta0 * 100).toFixed(1)}%), followed closely by{' '}
            <strong>Frequent urination (Polyuria)</strong> ({model.bernoulliSymptoms[1].trainScore.toFixed(2)}).
          </p>
        </section>

        <section className="pai-section" aria-labelledby="logistic-heading">
          <h2 id="logistic-heading">
            2. Combined Logistic Regression Model (σ of a Weighted Sum)
          </h2>
          <p>
            <strong>Probabilistic story:</strong> Instead of looking at one symptom at a time, we
            start from a baseline parameter <strong>w₀ = {model.logisticIntercept.toFixed(2)}</strong>
            , add a weight parameter <strong>wᵢ</strong> for every symptom present, and pass the
            total through the sigmoid curve <strong>σ(z) = 1 / (1 + e⁻ᶻ)</strong> (15 parameters
            total). Climbing the training log₁₀ likelihood score raises it to{' '}
            <strong>{model.logisticTrainScore.toFixed(2)}</strong>.
          </p>

          <h3>Interactive Symptom Calculator</h3>
          <p>Toggle symptoms below to see how their fitted parameters combine:</p>
          <div className="pai-button-row">
            <button
              type="button"
              className="pai-button pai-button-secondary"
              onClick={() => setActiveSymptoms({polydipsia: true, polyuria: true})}
            >
              Reset to thirst + urination
            </button>
            <button
              type="button"
              className="pai-button pai-button-secondary"
              onClick={() => setActiveSymptoms({})}
            >
              Clear all symptoms
            </button>
          </div>

          <div className="pai-symptom-grid">
            {model.logisticWeights.map(lw => {
              const checked = Boolean(activeSymptoms[lw.key]);
              const inputId = `sym-${lw.key}`;
              return (
                <label
                  key={lw.key}
                  htmlFor={inputId}
                  className={`pai-symptom-item ${checked ? 'pai-symptom-item-active' : ''}`}
                >
                  <input
                    id={inputId}
                    type="checkbox"
                    className="pai-checkbox"
                    checked={checked}
                    onChange={() => toggleSymptom(lw.key)}
                  />
                  <span>
                    {lw.label} ({lw.weight >= 0 ? '+' : ''}
                    {lw.weight.toFixed(2)})
                  </span>
                </label>
              );
            })}
          </div>

          <div className="pai-prediction-banner" aria-live="polite">
            <p style={{margin: '0 0 6px'}}>
              <strong>Predicted probability of early-stage diabetes:</strong>{' '}
              <span style={{fontSize: 24, fontWeight: 800, color: '#1d4ed8'}}>
                {(interactivePrediction.probability * 100).toFixed(1)}%
              </span>
            </p>
            <p style={{margin: 0}}>
              Weighted sum z = {model.logisticIntercept.toFixed(2)} (baseline)
              {interactivePrediction.contributions.map(c => (
                <span key={c.label}>
                  {' '}
                  {c.weight >= 0 ? '+' : '−'} {Math.abs(c.weight).toFixed(2)} ({c.label})
                </span>
              ))}{' '}
              = <strong>{interactivePrediction.z.toFixed(2)}</strong>
            </p>
          </div>

          <h3>Fitted Parameter Weights (Ordered by Magnitude)</h3>
          <div
            className="pai-chart-wrap"
            role="img"
            aria-label="Bar chart of the 14 fitted logistic regression symptom weight parameters"
          >
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={weightChartData}
                layout="vertical"
                margin={{top: 8, right: 24, bottom: 24, left: 16}}
              >
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" tick={{fontSize: 16, fill: '#0f172a'}} />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={175}
                  tick={{fontSize: 16, fill: '#0f172a'}}
                />
                <ReferenceLine x={0} stroke="#0f172a" />
                <Tooltip contentStyle={TOOLTIP_TEXT_STYLE} labelStyle={TOOLTIP_TEXT_STYLE} />
                <Bar dataKey="weight" name="Parameter weight (wᵢ)" fill="#1d4ed8" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p>
            Notice how{' '}
            <strong>Excessive thirst ({formatSignedWeight(weightByKey.polydipsia ?? 0)})</strong>{' '}
            and{' '}
            <strong>Frequent urination ({formatSignedWeight(weightByKey.polyuria ?? 0)})</strong>{' '}
            have by far the largest positive weights. A few symptoms (like <em>Itching</em> at{' '}
            {formatSignedWeight(weightByKey.itching ?? 0)}) have negative weights here because,{' '}
            <em>when holding the other symptoms fixed</em>, itching in this cohort occurred more
            often in negative cases that lacked thirst or frequent urination.
          </p>
        </section>

        <section className="pai-section" aria-labelledby="compare-heading">
          <h2 id="compare-heading">3. Model Comparison &amp; Calibration (Training Set)</h2>
          <div className="pai-table-wrap">
            <table className="pai-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Parameters</th>
                  <th>Train score (log₁₀)</th>
                  <th>Train accuracy (≥50%)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Baseline constant Bernoulli</td>
                  <td>1 (base rate)</td>
                  <td>{model.baseTrainScore.toFixed(2)}</td>
                  <td>{trainEvaluation.baseAccuracy.toFixed(1)}%</td>
                </tr>
                <tr>
                  <td>Best single-symptom Bernoulli ({model.bernoulliSymptoms[0].label})</td>
                  <td>2 (θ₁, θ₀)</td>
                  <td>{model.bernoulliSymptoms[0].trainScore.toFixed(2)}</td>
                  <td>{trainEvaluation.bernoulliAccuracy.toFixed(1)}%</td>
                </tr>
                <tr>
                  <td>Combined logistic regression</td>
                  <td>15 (w₀ + 14 weights)</td>
                  <td>{model.logisticTrainScore.toFixed(2)}</td>
                  <td>{trainEvaluation.logisticAccuracy.toFixed(1)}%</td>
                </tr>
              </tbody>
            </table>
          </div>

          <h3>Training Calibration (Logistic Regression)</h3>
          <p>
            Verdict: <strong>{trainEvaluation.calibration.verdict}</strong>.{' '}
            {trainEvaluation.calibration.verdictReason}
          </p>
          <CalibrationChart
            bins={trainEvaluation.calibration.bins}
            actualStroke="#0f766e"
            ariaLabel="Line chart comparing predicted probability against actual positive rate on the training set"
          />
        </section>

        <section className="pai-section" aria-labelledby="vault-heading">
          <h2 id="vault-heading">4. Locked Test Set ({model.testRecords} Untouched Records)</h2>
          {!testOpened ? (
            <div className="pai-vault-locked">
              <p style={{marginTop: 0}}>
                These <strong>{model.testRecords} records (25%)</strong> were locked away before any
                parameter fitting. Open the test set once to see how well the training models
                generalize to unseen questionnaires.
              </p>
              <button
                type="button"
                className="pai-button"
                onClick={() => setTestOpened(true)}
              >
                Open locked test set ({model.testRecords} records)
              </button>
            </div>
          ) : (
            <div className="pai-vault-open">
              <p style={{marginTop: 0}}>
                <strong>Locked test set opened:</strong> {testEvaluation.positiveCount} of{' '}
                {model.testRecords} test records are positive (
                {((testEvaluation.positiveCount / model.testRecords) * 100).toFixed(1)}%).
              </p>
              <div className="pai-table-wrap">
                <table className="pai-table">
                  <thead>
                    <tr>
                      <th>Model (parameters fitted on training set only)</th>
                      <th>Test score (log₁₀)</th>
                      <th>Test accuracy (≥50%)</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>Baseline constant Bernoulli</td>
                      <td>{testEvaluation.baseScore.toFixed(2)}</td>
                      <td>{testEvaluation.baseAccuracy.toFixed(1)}%</td>
                    </tr>
                    {testEvaluation.topSymptoms.map(item => (
                      <tr key={item.symptom.key}>
                        <td>Single-symptom Bernoulli: {item.symptom.label}</td>
                        <td>{item.testScore.toFixed(2)}</td>
                        <td>{item.testAccuracy.toFixed(1)}%</td>
                      </tr>
                    ))}
                    <tr>
                      <td>
                        <strong>Combined logistic regression (14 symptoms)</strong>
                      </td>
                      <td>
                        <strong>{testEvaluation.logisticScore.toFixed(2)}</strong>
                      </td>
                      <td>
                        <strong>{testEvaluation.logisticAccuracy.toFixed(1)}%</strong>
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <h3>Test Set Calibration</h3>
              <p>
                Verdict: <strong>{testEvaluation.calibration.verdict}</strong>.{' '}
                {testEvaluation.calibration.verdictReason}
              </p>
              <CalibrationChart
                bins={testEvaluation.calibration.bins}
                actualStroke="#1d4ed8"
                ariaLabel="Line chart comparing predicted probability against actual positive rate on the locked test set"
              />
              <p style={{marginBottom: 0}}>
                <strong>Result vs. initial guess:</strong> Just as guessed before looking,{' '}
                <em>Polydipsia</em> (excessive thirst) and <em>Polyuria</em> (frequent urination)
                remained the strongest individual predictors on the unseen test set, and combining all
                14 everyday symptoms with logistic regression raised the test score further.
              </p>
            </div>
          )}
        </section>

        <footer className="pai-footer">
          <p>
            <strong>Data:</strong>{' '}
            <a
              href="https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset"
              target="_blank"
              rel="noreferrer"
            >
              Early Stage Diabetes Risk Prediction Dataset
            </a>{' '}
            (UCI Machine Learning Repository #529, CC BY 4.0; collected via questionnaires at Sylhet
            Diabetes Hospital, Bangladesh). Note: because this is a clinical questionnaire cohort
            ({(model.baseRate * 100).toFixed(1)}% positive in the training split), probabilities
            reflect patients in this survey rather than the general population.
          </p>
        </footer>
      </main>
    </div>
  );
}
