import React, { useState, useEffect, useRef } from "react";
import study from "./study-data.json";
import training from "./training-data.json";
import model from "./model-parameters.json";
import calibration from "./calibration-data.json";
import test from "./test-evaluation.json";

// Add your name here. It appears in the hero and footer when it is not empty.
const AUTHOR = "Baris Soy";

/* ---------- Formatting ---------- */
const fmt = (n, digits = 2) => n.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const pct = n => fmt(n * 100) + "%";
const pp = n => fmt(n * 100) + " pp";
const int = n => n.toLocaleString("en-US");
const signed = n => (n >= 0 ? "+" : "−") + fmt(Math.abs(n));
const sigmoid = z => 1 / (1 + Math.exp(-z));
const clamp = (n, min, max) => Math.max(min, Math.min(max, n));

/* ---------- Model inputs, in coefficient order ---------- */
const summaries = study.training.numeric_feature_summaries;
const features = [
  { key: "age_midpoint", label: "Age group", unit: "years", initial: 65, step: 10, description: "Ten-year age interval encoded by its midpoint." },
  { key: "number_inpatient", label: "Prior inpatient visits", unit: "visits", initial: 0, practicalMax: 3, exact: true, description: "Recorded inpatient visits in the year preceding the index encounter." },
  { key: "number_emergency", label: "Prior emergency visits", unit: "visits", initial: 0, practicalMax: 4, exact: true, description: "Recorded emergency visits in the year preceding the index encounter." },
  { key: "time_in_hospital", label: "Hospital stay", unit: "days", initial: 4, description: "Days spent in hospital during the index encounter." },
  { key: "num_medications", label: "Medications", unit: "medications", initial: 16, exact: true, fullRow: true, description: "Number of medications recorded for the encounter." },
  { key: "number_diagnoses", label: "Diagnoses", unit: "diagnoses", initial: 7, fullRow: true, description: "Count of diagnoses recorded for the encounter." }
];
const initialValues = features.map(f => f.initial);

// Visit counts are highly skewed, so they are flagged above their practical
// range. Other features use three training standard deviations.
const isUnusual = (feature, value) => {
  if (feature.practicalMax) return value > feature.practicalMax;
  const s = summaries[feature.key];
  return Math.abs(value - s.mean) > 3 * s.population_std;
};

/* ---------- Figures derived from the published aggregates ---------- */
const nav = [
  ["research", "Research"], ["model", "Model"], ["training", "Training"],
  ["calibration", "Calibration"], ["evaluation", "Evaluation"], ["explorer", "Explorer"], ["conclusions", "Conclusions"]
];
const low = test.model.groups[0];
const high = test.model.groups[test.model.groups.length - 1];
const riskRatio = high.observed_rate / low.observed_rate;
// Relative change in the geometric mean probability given to recorded outcomes.
const geometricMeanGain = Math.pow(10, test.score_improvement_over_baseline / test.model.patients) - 1;
const trainingGain = training.standardized.final_score - training.training_constant_baseline_score;
const heroGroups = [
  { label: "Lowest-risk tenth", rate: low.observed_rate },
  { label: "All test patients", rate: test.model.observed_rate },
  { label: "Highest-risk tenth", rate: high.observed_rate }
];

/* ---------- Shared components ---------- */
function Section({ id, title, intro, children }) {
  return <section id={id} className="section">
    <div className="section-head"><h2>{title}</h2>{intro && <p>{intro}</p>}</div>
    {children}
  </section>;
}

function Panel({ title, children, plain, className = "" }) {
  return <div className={(plain ? "panel plain " : "panel ") + className}>{title && <h3>{title}</h3>}{children}</div>;
}

function Stat({ label, value, note, emphasis }) {
  return <div className={"stat" + (emphasis ? " emphasis" : "")}>
    <span className="stat-label">{label}</span><strong>{value}</strong>{note && <span className="stat-note">{note}</span>}
  </div>;
}

// Charts are drawn at the width of their own container, not the viewport,
// so they also fit a narrow preview pane.
function useElementWidth(initial = 320) {
  const ref = useRef(null);
  const [width, setWidth] = useState(initial);
  useEffect(() => {
    const node = ref.current;
    if (!node) return undefined;
    const measure = () => {
      const next = Math.floor(node.clientWidth);
      if (next > 0) setWidth(next);
    };
    measure();
    if (typeof ResizeObserver === "undefined") return undefined;
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

// A table becomes a keyboard stop only when it actually scrolls.
function Table({ caption, headers, rows }) {
  const ref = useRef(null);
  const [scrollable, setScrollable] = useState(false);
  useEffect(() => {
    const node = ref.current;
    if (!node) return undefined;
    const update = () => setScrollable(node.scrollWidth > node.clientWidth + 1);
    update();
    if (typeof ResizeObserver === "undefined") return undefined;
    const observer = new ResizeObserver(update);
    observer.observe(node);
    if (node.firstElementChild) observer.observe(node.firstElementChild);
    return () => observer.disconnect();
  }, [rows.length]);
  return <div className="table-wrap" ref={ref} tabIndex={scrollable ? 0 : undefined} role={scrollable ? "region" : undefined} aria-label={scrollable ? caption : undefined}>
    <table>
      <caption>{caption}</caption>
      <thead><tr>{headers.map((h, i) => <th key={i} scope="col">{h}</th>)}</tr></thead>
      <tbody>{rows.map((r, i) => <tr key={i}>{r.map((cell, j) => j === 0 ? <th key={j} scope="row">{cell}</th> : <td key={j}>{cell}</td>)}</tr>)}</tbody>
    </table>
  </div>;
}

// The recurring figure: 100 patients, with some filled in.
// The exact percentage always appears as text beside it.
function Hundred({ count, tone }) {
  return <svg className={"hundred " + tone} viewBox="0 0 100 100" aria-hidden="true" focusable="false">
    {Array.from({ length: 100 }, (_, i) => <circle key={i} className={i < count ? "on" : "off"} cx={5 + 10 * (i % 10)} cy={5 + 10 * Math.floor(i / 10)} r="3.7"/>)}
  </svg>;
}

function RateBars({ rows, label }) {
  const bar = (name, tone, value) => <div className="bar-line">
    <span>{name}</span>
    <div className="track" aria-hidden="true"><div className={"fill " + tone} style={{ width: Math.min(value * 100 / 0.25, 100) + "%" }}/></div>
    <strong>{pct(value)}</strong>
  </div>;
  return <figure>
    <figcaption>{label}</figcaption>
    <div className="bar-list">{rows.map(r => <div key={r.group} className="bar-row">
      <div className="bar-name">{r.group}<span>n={int(r.patients)}</span></div>
      {r.rates_reported === false
        ? <p className="muted">{r.patients === 0 ? "No records" : "Rate not reported (fewer than 100 records)."}</p>
        : <div>{bar("Predicted", "predicted", r.mean_predicted)}{bar("Observed", "observed", r.observed_rate)}</div>}
    </div>)}</div>
    <div className="bar-axis"><span>0%</span><span>25%</span></div>
  </figure>;
}

/* ---------- Hero ---------- */
function Hero() {
  return <div className="hero">
    <div>
      <p className="eyebrow">Stanford Probability for AI · Final project{AUTHOR && " · " + AUTHOR}</p>
      <h1>Predicting 30-day hospital readmission risk in patients with diabetes</h1>
      <p className="hero-intro">Can information available at discharge help assign meaningful probabilities of early readmission?</p>
      <p className="hero-note">Historical data · Educational research, not a clinically validated decision tool.</p>
      <div className="hero-links"><a className="hero-button" href="#evaluation">See the results</a><a className="hero-link" href="#explorer">Explore the model →</a></div>
    </div>
    <div className="hero-results">
      <h2>Of 100 unseen patients, how many had a recorded readmission in under 30 days?</h2>
      <div className="hero-groups">{heroGroups.map(g => <div key={g.label} className="hero-group">
        <Hundred count={Math.round(g.rate * 100)} tone="observed-dots"/>
        <div><strong>{Math.round(g.rate * 100)} in 100</strong><span>{g.label}</span><span>Observed {pct(g.rate)}</span></div>
      </div>)}</div>
      <p className="dot-key"><i aria-hidden="true"/>Filled dots are recorded early readmissions, rounded to whole patients.</p>
      <p>Patients are ranked by predicted risk, and each tenth is about 700 patients. The model made this ranking before their outcomes were examined. The highest group’s observed rate was {fmt(riskRatio)}× the lowest group’s. Even there, about {100 - Math.round(high.observed_rate * 100)} in 100 had no recorded early readmission.</p>
    </div>
  </div>;
}

/* ---------- Research ---------- */
function InpatientPattern() {
  return <div className="pattern-feature">
    <div>
      <h3>Prior hospital visits reveal a clear pattern</h3>
      <p>In the training data, recorded early readmissions were more common among patients with more inpatient visits in the previous year. Could several recorded characteristics together help estimate the risk?</p>
      <p className="muted">This is an unadjusted association, not a causal conclusion. The groups differ greatly in size.</p>
    </div>
    <figure>
      <figcaption>Observed training readmission rate by prior inpatient visits</figcaption>
      {study.training.previous_inpatient_readmission_rates.map(r => <div className="inpatient-row" key={r.group}>
        <span><strong>{r.group}</strong> {r.group === "1" ? "visit" : "visits"} <span className="muted">· {int(r.patients)} patients</span></span>
        <div className="inpatient-value">
          <div className="track" aria-hidden="true"><div className="fill observed" style={{ width: r.observed_rate / 0.30 * 100 + "%" }}/></div>
          <strong>{pct(r.observed_rate)}</strong>
        </div>
      </div>)}
      <div className="inpatient-axis"><span>0%</span><span>30%</span></div>
    </figure>
  </div>;
}

function ResearchSection() {
  const ps = study.partitions;
  const parts = [["Training", ps.training, "70%"], ["Calibration fit", ps.calibration_fit, "10%"], ["Development evaluation", ps.development_evaluation, "10%"], ["Locked test", ps.locked_test, "10%"]];
  return <Section id="research" title="About 9 in 100 patients had a recorded early readmission" intro={model.research_question}>
    <div className="stats-grid">
      <Stat label="Recorded encounters" value={int(study.raw_encounters)} note="UCI dataset, 1999–2008"/>
      <Stat label="Distinct patients" value={int(study.unique_patients)} note="One first-listed encounter per patient"/>
      <Stat label="Eligible patients" value={int(study.eligible_patients)} note={int(study.excluded_patients) + " excluded for death/hospice dispositions"} emphasis/>
    </div>
    <div className="two-col">
      <Panel plain title="What exactly is being predicted?">
        <p><strong>Y = 1</strong> means a recorded readmission in fewer than 30 days after discharge.</p>
        <p><strong>Y = 0</strong> means the dataset recorded another outcome: NO or &gt;30. It does not guarantee the patient was never readmitted elsewhere.</p>
        <p>I selected the first source-row encounter for each patient, then excluded death/hospice dispositions (codes {study.excluded_discharge_codes.join(", ")}). Encounter dates are unavailable. The first source row matches the lowest encounter ID, but chronology cannot be confirmed.</p>
      </Panel>
      <Panel plain title={"Random split, seed " + study.seed}>
        <figure>
          <figcaption>Disjoint patient partitions</figcaption>
          <div className="split-track" role="img" aria-label="70 percent training, 10 percent calibration fit, 10 percent development evaluation, 10 percent locked test">{parts.map((r, i) => <div key={r[0]} className={"seg" + i} style={{ width: r[2] }}/>)}</div>
          <div className="split-legend">{parts.map((r, i) => <div key={r[0]}><i className={"split-dot seg" + i} aria-hidden="true"/><div><strong>{r[0]}</strong><span>{r[2]} · {int(r[1])} patients</span></div></div>)}</div>
        </figure>
        <p>Training fits weights. Calibration fit learns a potential adjustment, and development evaluation decides whether to keep it. The locked test is reserved for the final evaluation.</p>
      </Panel>
    </div>
    <Panel title="The baseline: what if patient characteristics were ignored?">
      <div className="baseline-layout">
        <div className="baseline-number"><strong>{pct(study.training.early_readmission_rate)}</strong><span>Training readmission rate</span></div>
        <div>
          <p>{int(study.training.outcomes["<30"])} of {int(study.training.patients)} patients had a recorded early readmission in the training set. This proportion is the maximum-likelihood estimate for a constant Bernoulli probability.</p>
          <p>The question is whether a six-feature model can improve on this simple benchmark on unseen data.</p>
        </div>
      </div>
      <p style={{ marginTop: 18 }}><strong>My initial expectation:</strong> before examining the data, I noted that I was 60% confident the 30-day readmission rate among patients with diabetes would be around 5%. The training rate was higher, at {pct(study.training.early_readmission_rate)}. This guess was not used in the model.</p>
    </Panel>
    <InpatientPattern/>
  </Section>;
}

/* ---------- Model ---------- */
function ModelSection() {
  return <Section id="model" title="Six recorded facts become one probability" intro="Each eligible encounter has a binary outcome (Bernoulli). Its probability depends on the information available at discharge. Logistic regression turns a weighted sum into a number between zero and one.">
    <div className="two-col">
      <Panel plain title="Write the probability story">
        <div className="formula large">Yᵢ ~ Bernoulli(pᵢ)</div>
        <div className="formula large">zᵢ = θ₀ + θ₁xᵢ₁ + … + θ₆xᵢ₆</div>
        <div className="formula large">pᵢ = σ(zᵢ) = 1 / (1 + exp(−zᵢ))</div>
        <p>Six inputs, seven parameters including a bias. The model assumes the log-odds change linearly with each feature, holding the others fixed. For likelihood fitting, patient outcomes are modeled as conditionally independent given their features.</p>
      </Panel>
      <Panel plain title="Inputs available before or at discharge">
        <dl className="feature-list">{features.map(f => <div key={f.key}><dt>{f.label}</dt><dd>{f.description}</dd></div>)}</dl>
      </Panel>
    </div>
    <div className="weight-insight">
      <h3>What do the fitted weights mean?</h3>
      <div className="two-col">
        <div className="odds-card"><strong>{fmt(Math.exp(model.coefficients[2]))}×</strong><span>Modeled odds for one additional prior inpatient visit</span></div>
        <div className="odds-card"><strong>{fmt(Math.exp(10 * model.coefficients[1]))}×</strong><span>Modeled odds for a ten-year increase in age midpoint</span></div>
      </div>
      <p>For a feature change Δx, the odds p/(1−p) are multiplied by exp(θ × Δx), holding other features fixed. An odds multiplier is not a probability multiplier. These fitted associations are not causal effects.</p>
    </div>
    <Panel plain title="Maximum likelihood: how is a guess scored?">
      <p>If the patient returns early, the likelihood is p. Otherwise it is 1 − p. Multiply the likelihoods of all patients. Taking log10 changes the product into a sum and avoids multiplying extremely small numbers.</p>
      <div className="formula">Likelihood = ∏ᵢ [pᵢ^(yᵢ) × (1 − pᵢ)^(1 − yᵢ)]</div>
      <div className="formula">Score = Σᵢ [yᵢ log₁₀(pᵢ) + (1 − yᵢ) log₁₀(1 − pᵢ)]</div>
      <p>Higher log10 likelihood is better (closer to zero). Confident wrong predictions receive a large negative score. Maximum likelihood selects weights that maximize the score.</p>
    </Panel>
  </Section>;
}

/* ---------- Training ---------- */
function TrainingChart({ history, index, zoom }) {
  const [ref, width] = useElementWidth();
  const W = Math.max(255, width), H = 272, left = W < 420 ? 72 : 84, right = 19, top = 16, bottom = 42;
  const first = zoom ? 5 : 0, last = history[history.length - 1].iteration;
  const max = zoom ? -6200 : -6000, min = zoom ? -7000 : -15000;
  const data = history.filter(r => r.iteration >= first);
  const raw = training.raw.history.filter(r => r.iteration >= first && r.iteration <= last);
  const x = n => left + (n - first) / (last - first) * (W - left - right);
  const y = n => top + (max - n) / (max - min) * (H - top - bottom);
  const path = points => points.map((r, i) => (i ? "L" : "M") + x(r.iteration) + " " + y(r.score)).join(" ");
  const current = history[index];
  const baselineY = y(training.training_constant_baseline_score);
  const xticks = zoom ? (W < 420 ? [5, 20, 40, 58] : [5, 10, 20, 30, 40, 50, 58]) : (W < 420 ? [0, 20, 40, 58] : [0, 10, 20, 30, 40, 50, 58]);
  const yticks = zoom ? [-7000, -6800, -6600, -6400, -6200] : [-15000, -12000, -9000, -6000];
  return <figure>
    <figcaption>{zoom ? "Zoomed training score (iterations 5–58)" : "Full training score (iterations 0–58)"}</figcaption>
    <div className="axis-label">Summed log10 likelihood · higher is better</div>
    <div ref={ref} className="chart-measure">
      <svg className="chart" viewBox={"0 0 " + W + " " + H} role="img" aria-labelledby="train-title train-desc">
        <title id="train-title">Gradient-ascent score versus iteration</title>
        <desc id="train-desc">The standardized run passes the constant baseline between saved iterations 5 and 10. The original-unit run remains below the baseline through its last saved checkpoint at 10,000. Only saved points through iteration 58 are drawn here.</desc>
        {yticks.map(n => <g key={n}><line x1={left} y1={y(n)} x2={W - right} y2={y(n)} stroke="#dbe6e6"/><text x={left - 7} y={y(n) + 5} textAnchor="end">{int(n)}</text></g>)}
        {xticks.map(n => <g key={n}><line x1={x(n)} y1={H - bottom} x2={x(n)} y2={H - bottom + 5} stroke="#75888a"/><text x={x(n)} y={H - bottom + 22} textAnchor="middle">{n}</text></g>)}
        <path d={path(raw)} fill="none" stroke="#7c879a" strokeWidth="2.5" strokeDasharray="3 3"/>
        <path d={path(data)} fill="none" stroke="#087e80" strokeWidth="3" strokeLinejoin="round"/>
        <line x1={left} y1={baselineY} x2={W - right} y2={baselineY} stroke="#16333b" strokeWidth="2" strokeDasharray="8 5"/>
        {raw.map(r => <circle key={r.iteration} cx={x(r.iteration)} cy={y(r.score)} r="3" fill="#7c879a"/>)}
        {data.map(r => <circle key={r.iteration} cx={x(r.iteration)} cy={y(r.score)} r="4" fill="#087e80"/>)}
        {current.iteration >= first && <circle cx={x(current.iteration)} cy={y(current.score)} r="7" stroke="#0b4648" strokeWidth="3" fill="#fff"/>}
        <text x={(left + W - right) / 2} y={H - 1} textAnchor="middle">Iteration</text>
      </svg>
    </div>
    <div className="legend"><span><i className="swatch predicted"/>Standardized</span><span><i className="dash raw"/>Original units</span><span><i className="dash"/>Constant baseline</span></div>
    <p className="muted">Recorded checkpoints only; connecting lines guide the eye. The original-unit curve stops at its last saved point in this window (iteration 50). Its full 10,000-iteration result is reported below.</p>
  </figure>;
}

function TrainingSection() {
  const history = training.standardized.history;
  const [index, setIndex] = useState(history.length - 1);
  const [zoom, setZoom] = useState(true);
  const sample = history[index];
  const chooseIndex = i => {
    setIndex(i);
    if (history[i].iteration < 5) setZoom(false);
  };
  const chooseZoom = value => {
    setZoom(value);
    if (value && history[index].iteration < 5) setIndex(history.findIndex(r => r.iteration >= 5));
  };
  return <Section id="training" title="Scaled inputs let training converge in 58 iterations" intro="The model begins with seven zero weights, so every patient initially has probability 0.5. Gradient ascent climbs the likelihood hill, changing the weights to make the recorded outcomes more probable.">
    <div className="recipe">
      <div><strong>1. Write the model</strong><span>p = σ(weighted sum)</span></div>
      <div><strong>2. Score the guess</strong><span>Sum the log10 likelihoods.</span></div>
      <div><strong>3. Find the slope</strong><span>Compute each weight’s gradient.</span></div>
      <div><strong>4. Climb</strong><span>New weight = old weight + step × slope.</span></div>
    </div>
    <Panel title="Actual optimization history">
      <div className="toolbar">
        <p className="muted">The same training objective for both representations.</p>
        <label htmlFor="training-view">Graph view <select id="training-view" value={zoom ? "zoom" : "full"} onChange={e => chooseZoom(e.target.value === "zoom")}><option value="zoom">Zoom from iteration 5</option><option value="full">Full history to iteration 58</option></select></label>
      </div>
      <TrainingChart history={history} index={index} zoom={zoom}/>
      <div className="callout"><strong>Standardized training passes the baseline between checkpoints 5 and 10.</strong><span>The original-unit run still scored below the baseline at 10,000 iterations. This compares optimization efficiency under the chosen step-size rule, not the maximum possible score for unscaled features.</span></div>
      <div className="checkpoint">
        <div>
          <label htmlFor="checkpoint">Explore saved checkpoints</label>
          <input type="range" id="checkpoint" min={0} max={history.length - 1} value={index} onChange={e => chooseIndex(Number(e.target.value))} aria-valuetext={"Iteration " + sample.iteration}/>
          <div className="button-row"><button type="button" onClick={() => chooseIndex(Math.max(0, index - 1))} disabled={index === 0}>Previous</button><button type="button" onClick={() => chooseIndex(Math.min(history.length - 1, index + 1))} disabled={index === history.length - 1}>Next</button></div>
        </div>
        <div className="checkpoint-value" aria-live="polite" aria-atomic="true"><span>Iteration {sample.iteration}</span><strong>{fmt(sample.score)}</strong><span>Max |gradient|: {sample.max_abs_standardized_gradient.toExponential(3)}</span></div>
      </div>
      <div className="formula">Mean score gradient for weight j = Σ xᵢⱼ (yᵢ − pᵢ) / (n ln(10))</div>
      <p>The gradient uses the <strong>mean</strong> log10 likelihood, and the reported score is the <strong>sum</strong>. Both have the same maximum. Each gradient update used the entire training set.</p>
    </Panel>
    <div className="two-col">
      <Panel title="Why scale the features?">
        <p>Age, hospital days and counts have different scales. Standardizing each feature using the training mean and standard deviation helps the optimizer. The two experiments used fixed step sizes chosen from a curvature bound for each representation.</p>
        <Table caption="Same model, two training representations" headers={["Inputs", "Iterations", "Final score", "Converged"]} rows={[
          ["Original units", int(training.raw.iterations), fmt(training.raw.final_score), "No"],
          ["Standardized", int(training.standardized.iterations), fmt(training.standardized.final_score), "Yes"]
        ]}/>
        <p>The standardized run converged at the chosen gradient tolerance (10⁻⁶). I converted its fitted weights back to original units without changing predictions. This is a convergence result, not evidence that scaling changes the optimal model.</p>
      </Panel>
      <Panel title="Three different predictions">
        <Table caption="Training score: higher is better" headers={["Model", "Summed log10 score"]} rows={[
          ["Initial 50% for all", fmt(history[0].score)],
          ["Constant " + pct(training.training_base_probability) + " baseline", fmt(training.training_constant_baseline_score)],
          ["Fitted logistic regression", fmt(training.standardized.final_score)]
        ]}/>
        <div className="callout"><strong>{signed(trainingGain)} log10 points</strong><span>Training improvement over the fitted constant baseline. This is not yet evidence of performance on unseen patients.</span></div>
      </Panel>
    </div>
  </Section>;
}

/* ---------- Calibration ---------- */
function CalibrationChart({ groups, selected }) {
  const [ref, width] = useElementWidth();
  // The plot area is square, so equal distances on both axes mean equal risk.
  const W = clamp(width, 245, 440), left = 49, right = 16, top = 16, bottom = 37, hi = 0.20;
  const side = W - left - right, H = top + side + bottom;
  const x = v => left + v / hi * side;
  const y = v => top + side - v / hi * side;
  const ticks = W < 340 ? [0, 0.10, 0.20] : [0, 0.05, 0.10, 0.15, 0.20];
  const active = groups.find(g => String(g.group) === selected) || groups[0];
  return <figure>
    <figcaption>Calibration diagram: predicted versus observed rate</figcaption>
    <div className="axis-label">Observed readmission rate</div>
    <div ref={ref} className="chart-measure">
      <svg className="chart" style={{ maxWidth: W }} viewBox={"0 0 " + W + " " + H} role="img" aria-labelledby="cal-title cal-desc">
        <title id="cal-title">Calibration of ten predicted-risk groups</title>
        <desc id="cal-desc">Each point is a group of patients with similar predicted risk. A point on the diagonal has equal predicted and observed rates. The ringed point is the selected group; its exact values appear below.</desc>
        {ticks.map(t => <g key={t}><line x1={left} x2={W - right} y1={y(t)} y2={y(t)} stroke="#dbe6e6"/><line x1={x(t)} x2={x(t)} y1={top} y2={top + side} stroke="#e5eded"/><text x={left - 7} y={y(t) + 5} textAnchor="end">{Math.round(t * 100)}%</text><text x={x(t)} y={top + side + 22} textAnchor="middle">{Math.round(t * 100)}%</text></g>)}
        <line x1={x(0)} y1={y(0)} x2={x(hi)} y2={y(hi)} stroke="#75888a" strokeWidth="2" strokeDasharray="7 5"/>
        {groups.map(g => <circle key={g.group} cx={x(g.mean_predicted)} cy={y(g.observed_rate)} r="5.5" fill="#087e80" stroke="#fff" strokeWidth="1.5"><title>{`Group ${g.group}: predicted ${pct(g.mean_predicted)}, observed ${pct(g.observed_rate)}, n=${int(g.patients)}`}</title></circle>)}
        <circle cx={x(active.mean_predicted)} cy={y(active.observed_rate)} r="9" fill="none" stroke="#16333b" strokeWidth="3"/>
      </svg>
    </div>
    <div className="axis-label">Horizontal axis: mean predicted probability</div>
    <div className="legend"><span><i className="swatch predicted"/>Risk group</span><span><i className="dash neutral"/>Perfect calibration</span></div>
    <div className="selected-group" aria-live="polite" aria-atomic="true"><strong>Group {active.group}</strong><span>{int(active.patients)} patients</span><span>Predicted <b>{pct(active.mean_predicted)}</b> · Observed <b>{pct(active.observed_rate)}</b></span></div>
  </figure>;
}

function CalibrationSection() {
  const [partition, setPartition] = useState("locked_test");
  const [selected, setSelected] = useState("10");
  const views = {
    calibration_fit: { label: "Calibration fit", model: calibration.calibration_fit.base_model },
    development_evaluation: { label: "Development evaluation", model: calibration.development_evaluation.base_model },
    locked_test: { label: "Locked test", model: test.model }
  };
  const chosen = views[partition], r = chosen.model;
  const fit = calibration.calibration_fit, dev = calibration.development_evaluation;
  const scoreRow = (label, m) => [label, fmt(m.score), pp(m.weighted_mean_absolute_group_gap)];
  return <Section id="calibration" title="Predicted risk is reasonably close to observed rates" intro="If the model assigns a 10% chance to many similar patients, about 10% of that group should actually experience the recorded outcome. Calibration checks that prediction against reality.">
    <Panel>
      <div className="toolbar"><h3>Calibration of the original model</h3><label htmlFor="partition">Data partition <select id="partition" value={partition} onChange={e => setPartition(e.target.value)}>{Object.entries(views).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}</select></label></div>
      <div className="calibration-layout">
        <div>
          <label className="group-picker" htmlFor="risk-group">Inspect risk group <select id="risk-group" value={selected} onChange={e => setSelected(e.target.value)}>{r.groups.map(g => <option key={g.group} value={String(g.group)}>Group {g.group}{g.group === 1 ? " (lowest risk)" : g.group === 10 ? " (highest risk)" : ""}</option>)}</select></label>
          <CalibrationChart groups={r.groups} selected={selected}/>
        </div>
        <div className="calibration-summary">
          <div className="mini-stats"><Stat label="Mean predicted" value={pct(r.mean_predicted)}/><Stat label="Observed" value={pct(r.observed_rate)}/></div>
          <Stat label="Weighted mean absolute group gap" value={pp(r.weighted_mean_absolute_group_gap)} note={int(r.patients) + " patients in 10 approximately equal-size groups"}/>
          <p>Below the diagonal, predicted risk exceeds observed frequency. Above it, predicted risk is too low. With finite groups, observed rates can fluctuate even if the underlying probabilities are correct. I did not estimate uncertainty intervals.</p>
          <p>Overconfident predictions concentrate too much probability on an outcome; underconfident predictions are too cautious. These grouped rates reveal risk over- or underestimation, not a complete diagnosis of either behavior.</p>
        </div>
      </div>
      <details><summary>View all ten groups and counts</summary><Table caption={chosen.label + " calibration groups"} headers={["Risk group", "Patients", "Readmissions", "Predicted", "Observed", "Observed − predicted"]} rows={r.groups.map(g => [g.group, int(g.patients), int(g.observed_count), pct(g.mean_predicted), pct(g.observed_rate), signed(g.observed_minus_predicted * 100) + " pp"])}/></details>
    </Panel>
    <Panel title="I tested a calibration adjustment and rejected it">
      <p>I fitted two additional parameters on the calibration-fit partition: adjusted probability = σ(a + bz), where z is the original weighted sum. I then compared the unchanged and adjusted models on the separate development evaluation partition.</p>
      <div className="formula">a = {fmt(calibration.calibration_parameters.a, 4)}, b = {fmt(calibration.calibration_parameters.b, 4)}</div>
      <Table caption="Calibration adjustment: score higher is better; gap lower is better" headers={["Partition / model", "Score", "Group gap"]} rows={[
        scoreRow("Calibration fit, original", fit.base_model),
        scoreRow("Calibration fit, adjusted", fit.adjusted_model),
        scoreRow("Development, original", dev.base_model),
        scoreRow("Development, adjusted", dev.adjusted_model)
      ]}/>
      <div className="callout"><strong>Decision: retain the original model.</strong><span>The adjustment made small improvements on its fitting data but small deteriorations on the independent development data. It showed no convincing benefit under the pre-agreed rule requiring improvement in both metrics. The test set remained locked throughout this decision.</span></div>
    </Panel>
  </Section>;
}

/* ---------- Evaluation ---------- */
function EvaluationSection() {
  const [groupType, setGroupType] = useState("age");
  const list = test.subgroups[groupType].map(g => g.group === "Unknown/other" ? { ...g, group: "Unknown" } : g);
  const middleAge = test.subgroups.age.find(g => g.group === "40–59");
  const cell = (g, key) => g.rates_reported ? pct(g[key]) : g.patients === 0 ? "No records" : "Not reported";
  return <Section id="evaluation" title="The model beats the base rate, modestly" intro="On December 17, 2026, the coefficients, baseline and evaluation criteria were frozen. I authorized the one-time test evaluation, and the data were relocked after aggregate results were saved. No test outcomes influenced training or model selection.">
    <div className="stats-grid">
      <Stat label="Patients" value={int(test.model.patients)} note={int(test.model.observed_count) + " recorded early readmissions"}/>
      <Stat label="Score improvement" value={signed(test.score_improvement_over_baseline)} note="Log10 likelihood points, all patients combined" emphasis/>
      <Stat label="Log loss reduction" value={pct(test.relative_log_loss_reduction)} note="Relative to constant baseline"/>
    </div>
    <div className="two-col">
      <Panel title="Comparing predictive scores">
        <Table caption="Locked test score: higher is better" headers={["Model", "Score"]} rows={[["Constant training baseline", fmt(test.baseline_score)], ["Frozen logistic regression", fmt(test.model.score)]]}/>
        <p>Both models score exactly the same previously unseen cases. The constant model predicts {pct(model.baseline_probability)} for everyone; logistic regression uses six features.</p>
        <p><strong>What does {signed(test.score_improvement_over_baseline)} mean?</strong> Each model assigns a probability to the outcome that was actually recorded for each patient. Across {int(test.model.patients)} patients, the geometric mean of those probabilities was about {pct(geometricMeanGain)} higher, in relative terms, for the logistic model than for the baseline. This is not an improvement in classification accuracy, and it is not a gain in percentage points.</p>
        <p><strong>Interpretation:</strong> the frozen model scored higher on this sample, with a modest improvement. I did not estimate uncertainty for the difference, and this is not proof of generalizable benefit.</p>
      </Panel>
      <Panel title="Risk differentiation on unseen patients">
        <RateBars label="Lowest and highest tenths by predicted risk" rows={[{ ...low, group: "Lowest tenth" }, { ...high, group: "Highest tenth" }]}/>
        <div className="callout"><strong>{fmt(riskRatio)}× observed risk ratio</strong><span>Highest vs lowest tenth by predicted risk. This is a descriptive association, not a causal effect or a clinical treatment threshold.</span></div>
      </Panel>
    </div>
    <Panel>
      <div className="toolbar"><h3>Subgroup evaluation</h3><label htmlFor="subgroup">Group by <select id="subgroup" value={groupType} onChange={e => setGroupType(e.target.value)}><option value="age">Age</option><option value="recorded_gender">Recorded gender</option></select></label></div>
      <div className="two-col">
        <RateBars label={"Average calibration by " + (groupType === "age" ? "age group" : "recorded gender")} rows={list}/>
        <div>
          <p>Age is an input to the model; recorded gender is not. Both are used to inspect the model’s behavior in prespecified subgroups.</p>
          <Table caption="Locked test subgroup counts and calibration" headers={["Group", "Patients", "Predicted", "Observed"]} rows={list.map(g => [g.group, int(g.patients), cell(g, "mean_predicted"), cell(g, "observed_rate")])}/>
          <p>Differences within finite subgroups may reflect sampling variation or model limitations. This descriptive comparison does not establish fairness, and is not a complete assessment of subgroup calibration. No rate is shown for groups below 100 records.</p>
          {groupType === "age" && middleAge && <div className="callout"><strong>Age 40–59: an area for improvement</strong><span>Predicted {pct(middleAge.mean_predicted)} versus observed {pct(middleAge.observed_rate)}. Training rates were fairly flat across ages 20–59 (about 7–8%). A linear age effect may be too simple, though this does not establish the cause of the subgroup difference. No model changes followed the test.</span></div>}
          {groupType === "recorded_gender" && <p>The “Unknown” group was defined before the test was opened. The random split placed all three eligible patients with an unknown recorded gender in the training set, so this group has no test records.</p>}
        </div>
      </div>
    </Panel>
  </Section>;
}

/* ---------- Explorer ---------- */
function SigmoidChart({ z, p }) {
  const [ref, width] = useElementWidth();
  const W = Math.max(245, width), H = 200, left = 49, right = 17, top = 12, bottom = 34;
  const bound = Math.max(6, Math.ceil(Math.abs(z)));
  const x = v => left + (v + bound) / (2 * bound) * (W - left - right);
  const y = v => top + (1 - v) * (H - top - bottom);
  const curve = Array.from({ length: 121 }, (_, i) => {
    const v = -bound + 2 * bound * i / 120;
    return (i ? "L" : "M") + x(v) + " " + y(sigmoid(v));
  }).join(" ");
  return <figure>
    <figcaption>Sigmoid: weighted sum (z) → probability</figcaption>
    <div className="chart-measure" ref={ref}>
      <svg className="chart" viewBox={"0 0 " + W + " " + H} role="img" aria-labelledby="sigmoid-title sigmoid-desc">
        <title id="sigmoid-title">Interactive logistic sigmoid</title>
        <desc id="sigmoid-desc">The highlighted point moves with the hypothetical inputs, showing the weighted sum on the horizontal axis and its probability on the vertical axis.</desc>
        {[0, 0.5, 1].map(t => <g key={t}><line x1={left} x2={W - right} y1={y(t)} y2={y(t)} stroke="#dbe6e6"/><text x={left - 7} y={y(t) + 5} textAnchor="end">{Math.round(t * 100)}%</text></g>)}
        {[-bound, 0, bound].map(t => <g key={t}><line x1={x(t)} x2={x(t)} y1={H - bottom} y2={H - bottom + 5} stroke="#75888a"/><text x={x(t)} y={H - bottom + 23} textAnchor="middle">{t}</text></g>)}
        <path d={curve} stroke="#087e80" strokeWidth="3" fill="none"/>
        <line x1={x(z)} x2={x(z)} y1={y(0)} y2={y(p)} stroke="#16333b" strokeDasharray="4 4" strokeWidth="2"/>
        <circle cx={x(z)} cy={y(p)} r="7.5" fill="#16333b" stroke="#fff" strokeWidth="2"/>
      </svg>
    </div>
    <div className="formula">z = {fmt(z, 4)} → σ(z) = {fmt(p, 4)}</div>
  </figure>;
}

// Typed text stays local until Enter or blur. Only whole numbers inside the
// range are applied. Anything else stays visible, is marked as invalid and
// leaves the prediction unchanged. The visible error replaces the label text
// on the same line, so nothing below it moves.
function CountField({ id, label, value, min, max, invalid, onInvalid, onCommit }) {
  const [draft, setDraft] = useState(String(value));
  useEffect(() => { setDraft(String(value)); }, [value]);
  const restore = () => { setDraft(String(value)); onInvalid(false); };
  const commit = () => {
    const text = draft.trim();
    if (text === "") { restore(); return; }
    const next = /^[0-9]+$/.test(text) ? Number(text) : NaN;
    if (!(next >= min && next <= max)) { onInvalid(true); return; }
    onInvalid(false);
    setDraft(String(next));
    if (next !== value) onCommit(next);
  };
  const onKeyDown = e => {
    if (e.key === "Enter") commit();
    if (e.key === "Escape") restore();
  };
  return <div className="count-entry">
    <label htmlFor={id} className={invalid ? "invalid" : undefined}>{invalid ? "Whole number " + min + "–" + max : "Exact count (" + min + "–" + max + ")"}</label>
    <input id={id} type="text" inputMode="numeric" autoComplete="off" value={draft}
      aria-label={"Exact count for " + label + ", " + min + " to " + max}
      aria-invalid={invalid} aria-describedby={id + "-error"}
      onChange={e => { setDraft(e.target.value); if (invalid) onInvalid(false); }}
      onBlur={commit} onKeyDown={onKeyDown}/>
    <span id={id + "-error"} className="sr-only" aria-live="assertive">{invalid ? "Not applied. Enter a whole number from " + min + " to " + max + "." : ""}</span>
  </div>;
}

function FeatureControl({ feature, index, value, extended, invalid, resetCount, onInvalid, onChange }) {
  const { minimum: min, maximum: max } = summaries[feature.key];
  const sliderMax = feature.practicalMax && !extended ? feature.practicalMax : max;
  const isAge = feature.key === "age_midpoint";
  const ageRange = v => (v - 5) + "–" + (v + 4);
  const unusual = isUnusual(feature, value);
  const spoken = isAge ? (value - 5) + " to " + (value + 4) + " years, midpoint " + value : value + " " + feature.unit;
  return <div className={"control" + (feature.fullRow ? " full-row" : "")}>
    <label htmlFor={"feature-" + index}>{feature.label}<strong>{isAge ? ageRange(value) + " (midpoint " + value + ")" : value + " " + feature.unit}</strong></label>
    <input id={"feature-" + index} type="range" min={min} max={sliderMax} step={feature.step || 1} value={value} onChange={e => onChange(index, Number(e.target.value))} aria-valuetext={spoken + (unusual ? ", unusual value" : "")}/>
    <div className="endpoints"><span>{isAge ? ageRange(min) : min}</span>{unusual && <span className="unusual-tag">Unusual</span>}<span>{isAge ? ageRange(max) : sliderMax}</span></div>
    {feature.exact && <CountField key={resetCount} id={"count-" + index} label={feature.label} value={value} min={min} max={max} invalid={invalid} onInvalid={flag => onInvalid(feature.key, flag)} onCommit={v => onChange(index, v)}/>}
  </div>;
}

function ModelExplorer() {
  const [values, setValues] = useState(initialValues);
  const [extended, setExtended] = useState({});
  const [invalid, setInvalid] = useState({});
  const [resetCount, setResetCount] = useState(0);
  const [outcome, setOutcome] = useState("1");
  const [announcement, setAnnouncement] = useState("");
  const firstRender = useRef(true);
  const [gridRef, gridWidth] = useElementWidth();
  const wide = gridWidth >= 860;

  const contributions = values.map((v, i) => v * model.coefficients[i + 1]);
  const z = model.coefficients[0] + contributions.reduce((a, b) => a + b, 0);
  const p = sigmoid(z);
  const likelihood = outcome === "1" ? p : 1 - p;
  const count = Math.round(p * 100);
  const unusual = features.filter((f, i) => isUnusual(f, values[i]));
  const hasInvalid = Object.values(invalid).some(Boolean);
  const status = hasInvalid ? "Invalid count not applied"
    : unusual.length === 0 ? "Educational demonstration only"
    : unusual.length === 1 ? "Unusual input: use caution"
    : unusual.length + " unusual inputs: use caution";

  // One delayed announcement replaces an update on every slider step.
  const spoken = "Estimated probability " + pct(p) + ", about " + count + " in 100."
    + (unusual.length ? " Unusual: " + unusual.map(f => f.label).join(", ") + "." : "");
  useEffect(() => {
    if (firstRender.current) { firstRender.current = false; return undefined; }
    const timer = setTimeout(() => setAnnouncement(spoken), 600);
    return () => clearTimeout(timer);
  }, [spoken]);

  const markInvalid = (key, flag) => setInvalid(prev => Boolean(prev[key]) === flag ? prev : { ...prev, [key]: flag });
  // Once a visit slider is extended, its scale stays fixed until reset.
  const changeValue = (i, v) => {
    const f = features[i];
    if (f.practicalMax && v > f.practicalMax) setExtended(prev => ({ ...prev, [f.key]: true }));
    markInvalid(f.key, false);
    setValues(prev => prev.map((old, j) => i === j ? v : old));
  };
  const reset = () => {
    setValues([...initialValues]);
    setExtended({});
    setInvalid({});
    setResetCount(n => n + 1);
    setOutcome("1");
  };
  const sigmoidPanel = <Panel className="sigmoid-panel"><SigmoidChart z={z} p={p}/></Panel>;

  return <Section id="explorer" title="Explore the frozen model" intro="Change a hypothetical patient profile and watch the fitted probability respond. Filled dots show about how many of 100 patients given this same estimate would return early, if the estimate is right.">
    <p className="notice"><strong>Educational demonstration only.</strong> Not for clinical decisions or individual medical advice. These are simulated inputs, not patient records. The starting profile uses training averages, rounded to the nearest available input. Even individually plausible values may form combinations not represented in the historical data.</p>
    <p className="sr-only" role="status">{announcement}</p>
    <div ref={gridRef} className={"explorer-grid" + (wide ? " wide" : "")}>
      <div className="live">
        <div className="prediction">
          <div className="prediction-main">
            <div>
              <span>Estimated probability</span>
              <div className="prediction-value"><strong>{pct(p)}</strong><span>about {count} in 100</span></div>
              <span className="baseline-key"><i aria-hidden="true"/>Training baseline {pct(model.baseline_probability)}</span>
            </div>
            <Hundred count={count} tone="predicted-dots"/>
          </div>
          <div className="prob-track" aria-hidden="true"><div style={{ width: p * 100 + "%" }}/><i style={{ left: model.baseline_probability * 100 + "%" }}/></div>
          <p className={"status-line" + (hasInvalid || unusual.length ? " warn" : "")}>{status}</p>
        </div>
        {wide && sigmoidPanel}
      </div>
      <Panel title="Hypothetical input" className="input-panel">
        <div className="controls">{features.map((f, i) => <FeatureControl key={f.key} feature={f} index={i} value={values[i]} extended={Boolean(extended[f.key])} invalid={Boolean(invalid[f.key])} resetCount={resetCount} onInvalid={markInvalid} onChange={changeValue}/>)}</div>
        <button type="button" className="primary-button" onClick={reset}>Reset hypothetical profile</button>
        <p className="muted control-note">Type an exact count and press Enter to apply it. Only whole numbers within the range shown are accepted. Visit sliders start with a practical range and extend to the training maximum when you enter a larger count. “Unusual” means above that practical range for visits, or more than three training standard deviations from the mean for other inputs. It is a descriptive rule, not a medical threshold.</p>
      </Panel>
    </div>
    {!wide && sigmoidPanel}
    <Panel title="How the probability is built" className="breakdown">
      <Table caption="Original-unit contributions (rounded for display)" headers={["Term", "Input", "Weight", "Product"]} rows={[
        ["Bias", "1", fmt(model.coefficients[0], 5), fmt(model.coefficients[0], 4)],
        ...features.map((f, i) => [f.label, i === 0 ? values[i] + " (midpoint)" : values[i], fmt(model.coefficients[i + 1], 5), fmt(contributions[i], 4)])
      ]}/>
      <div className="outcome-control"><label htmlFor="hypothetical-outcome">If the recorded outcome were…</label><select id="hypothetical-outcome" value={outcome} onChange={e => setOutcome(e.target.value)}><option value="1">Early readmission (Y = 1)</option><option value="0">No recorded early readmission (Y = 0)</option></select></div>
      <div className="mini-stats"><Stat label="Likelihood of outcome" value={fmt(likelihood, 4)}/><Stat label="Log10 score" value={fmt(Math.log10(likelihood), 4)}/></div>
      <p>Only the hypothetical prediction changes. The trained weights, scores and test results remain frozen.</p>
    </Panel>
  </Section>;
}

/* ---------- Conclusions ---------- */
function ConclusionsSection() {
  return <Section id="conclusions" title="What the study shows, and what it does not" intro="A modest, informative result. It is not a claim that hospital readmissions can now be reliably prevented or individually predicted.">
    <div className="two-col">
      <Panel plain title="Findings">
        <ul className="clean-list">
          <li>The frozen logistic model improved the independent test score by {signed(test.score_improvement_over_baseline)} log10 points ({pct(test.relative_log_loss_reduction)} lower log loss).</li>
          <li>The predicted-risk groups differentiated observed rates: {pct(low.observed_rate)} in the lowest tenth and {pct(high.observed_rate)} in the highest.</li>
          <li>Aggregate calibration was reasonably close; mean predicted risk was {pct(test.model.mean_predicted)}, observed rate {pct(test.model.observed_rate)}, and the weighted absolute ten-group gap {pp(test.model.weighted_mean_absolute_group_gap)}.</li>
          <li>Recalibration did not justify replacing the original model when assessed on separate development data.</li>
        </ul>
      </Panel>
      <Panel plain title="Limitations and next research">
        <ul className="clean-list">
          <li>Historical observational data from 1999–2008, not contemporary hospital practice; external generalization was not tested.</li>
          <li>Recorded readmissions may omit admissions elsewhere; encounter dates are unavailable. The source-row choice is not verified chronology.</li>
          <li>Six features and linear log-odds simplify a complex clinical process. Correlation does not establish causation.</li>
          <li>Subgroup average calibration is not a comprehensive fairness evaluation. AUROC was not among the prespecified reported measures. No clinical validation or intervention benefit has been established.</li>
          <li>Future work could evaluate temporal or external cohorts, more predictors and uncertainty without reusing this locked test for tuning.</li>
        </ul>
      </Panel>
    </div>
    <Panel plain title="Data, reproducibility and AI assistance">
      <p><strong>Data source:</strong> Clore, J., Cios, K., DeShazo, J., &amp; Strack, B. (2014). <em>{study.dataset}</em>. {study.source}. <a href="https://doi.org/10.24432/C5230J" target="_blank" rel="noreferrer">DOI: 10.24432/C5230J</a> · <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>. Source files: diabetic_data.csv and IDS_mapping.csv. I adapted the source data by selecting the study cohort, encoding features, partitioning patients and aggregating research results. The application contains only aggregate statistics and fitted coefficients, not patient-level records.</p>
      <p><strong>My decisions:</strong> I selected the research question, target and eligibility, six predictors, age encoding, split and seed, zero initialization, logistic regression with MLE/gradient ascent, scaling experiment, baseline, calibration comparison, original model retention, subgroup approach, one-time test authorization, interpretation and case-study design.</p>
      <p><strong>AI assistance:</strong> ChatGPT explained concepts, proposed options, implemented and ran Python analyses, generated aggregate research results, maintained the decision log and built the original React presentation and its first revision. Claude reviewed the design, data presentation and teaching clarity in two rounds, then rewrote the presentation code based on those reviews and made targeted usability corrections that I requested. The model, parameters and results were not changed. I selected and reviewed the major decisions and interpretation.</p>
      <p>Supporting Python scripts and a decision log document the data preparation, training, calibration and evaluation. Zero weights were the initial parameter guess and were not based on my initial expectation. No patient data were fabricated or included in this app. The explorer uses explicitly hypothetical inputs.</p>
    </Panel>
  </Section>;
}

/* ---------- Application ---------- */
export default function App() {
  return <div className="readmission-app">
    <style>{styles}</style>
    <a href="#main-content" className="skip">Skip to main content</a>
    <header className="topbar"><div className="topbar-inner">
      <div className="brand"><span className="brand-mark" aria-hidden="true"><i/><i/><i/><i/></span><span>Readmission study</span></div>
      <nav aria-label="Project sections">{nav.map(([id, label]) => <a key={id} href={"#" + id}>{label}</a>)}</nav>
    </div></header>
    <main id="main-content" tabIndex={-1}>
      <Hero/>
      <ResearchSection/>
      <ModelSection/>
      <TrainingSection/>
      <CalibrationSection/>
      <EvaluationSection/>
      <ModelExplorer/>
      <ConclusionsSection/>
      <footer>{AUTHOR && AUTHOR + " · "}Stanford Probability for AI · Educational final project · Data: UCI Diabetes 130-US Hospitals, 1999–2008</footer>
    </main>
  </div>;
}

/* Color meaning: teal = predicted, amber = observed, dark ink = baseline or
   current selection. Layout responds to the app's own width. */
const styles = `
.readmission-app{--ink:#16333b;--muted:#486269;--teal:#087e80;--teal-dark:#075e60;--amber:#b56a22;--dark:#102e38;--line:#d7e3e3;--paper:#f5f8f7;--tint:#e7f4ef;--error:#9b2c1c;container-type:inline-size;container-name:readmission;background:var(--paper);color:var(--ink);font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-size:16px;line-height:1.55;min-height:100vh;font-variant-numeric:tabular-nums}
.readmission-app,.readmission-app *,.readmission-app *::before,.readmission-app *::after{box-sizing:border-box}
.readmission-app p{margin:0 0 14px}
.readmission-app p:last-child{margin-bottom:0}
.readmission-app a{color:var(--teal)}
.readmission-app a:focus-visible,.readmission-app button:focus-visible,.readmission-app select:focus-visible,.readmission-app input:focus-visible,.readmission-app summary:focus-visible,.readmission-app .table-wrap:focus-visible{outline:3px solid #ba641b;outline-offset:4px}
.readmission-app .sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap;border:0}
.readmission-app .skip{position:absolute;top:-100px;left:12px;padding:12px;color:#fff;background:var(--dark);z-index:20}
.readmission-app .skip:focus{top:12px}
.readmission-app .muted{color:var(--muted)}

.readmission-app .topbar{background:#fff;border-bottom:1px solid var(--line)}
.readmission-app .topbar-inner{max-width:1240px;margin:auto;padding:14px 24px;display:flex;align-items:center;gap:12px 28px;justify-content:space-between;flex-wrap:wrap}
.readmission-app .brand{display:flex;align-items:center;gap:10px;font-size:18px;font-weight:700;white-space:nowrap}
.readmission-app .brand-mark{display:grid;grid-template-columns:repeat(2,9px);gap:3px}
.readmission-app .brand-mark i{width:9px;height:9px;border-radius:50%;border:2px solid var(--muted)}
.readmission-app .brand-mark i:first-child{background:var(--amber);border-color:var(--amber)}
.readmission-app nav{display:flex;gap:8px 18px;flex-wrap:wrap;align-items:center}
.readmission-app nav a{color:var(--ink);text-decoration:none;font-weight:550}
.readmission-app nav a:hover{text-decoration:underline}
.readmission-app main{max-width:1240px;margin:auto;padding:26px 24px 0;outline:none}

.readmission-app h1{font-size:clamp(34px,4cqi,50px);line-height:1.12;letter-spacing:-1.4px;margin:0 0 18px;font-weight:750;color:inherit}
.readmission-app h2{font-size:30px;letter-spacing:-.6px;line-height:1.22;margin:0 0 9px}
.readmission-app h3{margin:0 0 13px;font-size:21px;line-height:1.28;letter-spacing:-.25px}

.readmission-app .hero{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:36px;padding:40px;border-radius:16px;color:#fff;background:var(--dark);align-items:center}
.readmission-app .eyebrow{font-weight:650;color:#a7d8d5}
.readmission-app .hero-intro{font-size:20px;color:#d7e9e9;max-width:680px}
.readmission-app .hero-note{color:#bfd3d4}
.readmission-app .hero-links{display:flex;gap:20px;align-items:center;flex-wrap:wrap;margin-top:23px}
.readmission-app .hero-button{display:inline-block;padding:11px 18px;background:#d6f1e9;color:#103e40;font-weight:700;border-radius:8px;text-decoration:none}
.readmission-app .hero-link{color:#fff;font-weight:650}
.readmission-app .hero-results{border:1px solid #477077;background:#193d47;border-radius:12px;padding:24px;color:#e0eeee}
.readmission-app .hero-results h2{font-size:20px;letter-spacing:-.2px;line-height:1.35;margin:0 0 18px;color:#fff}
.readmission-app .hero-groups{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px}
.readmission-app .hero-group{min-width:0}
.readmission-app .hero-group strong{display:block;margin-top:10px;font-size:21px;line-height:1.25;color:#ffd9ae}
.readmission-app .hero-group span{display:block;line-height:1.35;color:#d4e7e7}
.readmission-app .dot-key{margin-top:18px;color:#d4e7e7}
.readmission-app .dot-key i{display:inline-block;width:11px;height:11px;border-radius:50%;background:#f2ad66;margin-right:8px}
.readmission-app .hundred{display:block;width:100%;height:auto}
.readmission-app .hundred .off{fill:none;stroke:#86a9ad;stroke-width:1}
.readmission-app .observed-dots .on{fill:#f2ad66}
.readmission-app .predicted-dots .on{fill:#9fe3d4}

.readmission-app .section{padding-top:34px;margin-top:30px;scroll-margin-top:10px}
.readmission-app .section + .section{border-top:1px solid var(--line)}
.readmission-app .section-head{margin-bottom:19px;max-width:920px}
.readmission-app .section-head p{font-size:18px;color:var(--muted)}
.readmission-app .panel{min-width:0;background:#fff;border:1px solid var(--line);border-radius:12px;padding:23px;margin-bottom:16px}
.readmission-app .panel.plain{background:transparent;border:0;border-top:2px solid #cbdedd;border-radius:0;padding:18px 4px}
.readmission-app .two-col{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-bottom:16px}
.readmission-app .two-col>.panel{margin-bottom:0}
.readmission-app .panel .two-col:last-child{margin-bottom:0}

.readmission-app .stats-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:16px}
.readmission-app .stat{min-width:0;display:flex;flex-direction:column;gap:4px;background:#fff;border:1px solid var(--line);border-radius:12px;padding:18px 20px}
.readmission-app .stat.emphasis{background:var(--tint);border-color:#b6ddd1}
.readmission-app .stat-label{font-weight:630;color:var(--muted)}
.readmission-app .stat strong{font-size:31px;line-height:1.2;letter-spacing:-.6px;color:var(--dark)}
.readmission-app .stat-note{color:var(--muted)}
.readmission-app .mini-stats{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-bottom:12px}
.readmission-app .mini-stats .stat{padding:12px}
.readmission-app .mini-stats .stat strong{font-size:24px}

.readmission-app figure{margin:0;min-width:0}
.readmission-app figcaption{font-weight:650;margin:0 0 10px}
.readmission-app .split-track{display:flex;overflow:hidden;border-radius:8px;height:22px;margin:10px 0 18px;gap:2px}
.readmission-app .seg0{background:var(--teal)}
.readmission-app .seg1{background:#81c7bc}
.readmission-app .seg2{background:#a9babd}
.readmission-app .seg3{background:#224a66}
.readmission-app .split-legend{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-bottom:17px}
.readmission-app .split-legend>div{display:flex;gap:10px;align-items:flex-start}
.readmission-app .split-legend>div>div{display:flex;flex-direction:column}
.readmission-app .split-legend span{color:var(--muted)}
.readmission-app .split-dot{flex:0 0 14px;height:14px;border-radius:3px;margin-top:5px}
.readmission-app .baseline-layout{display:grid;grid-template-columns:220px minmax(0,1fr);gap:22px;align-items:center}
.readmission-app .baseline-number{background:var(--tint);padding:20px;border-radius:10px;display:flex;flex-direction:column}
.readmission-app .baseline-number strong{font-size:42px;color:var(--teal-dark);line-height:1.2}
.readmission-app .pattern-feature{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);gap:28px;align-items:center;background:#fff8ef;border:1px solid #ecd8bd;border-radius:12px;padding:24px}
.readmission-app .inpatient-row{margin:12px 0}
.readmission-app .inpatient-value{display:grid;grid-template-columns:minmax(0,1fr) 73px;gap:10px;align-items:center;margin-top:4px}
.readmission-app .inpatient-value>strong{text-align:right}
.readmission-app .inpatient-axis{display:flex;justify-content:space-between;margin-right:83px;color:var(--muted)}

.readmission-app .formula{font-size:17px;background:#eef5f4;border-left:4px solid var(--teal);padding:12px 15px;overflow-wrap:anywhere;margin:12px 0;font-family:ui-monospace,SFMono-Regular,Consolas,monospace}
.readmission-app .formula.large{font-size:19px}
.readmission-app .feature-list{margin:0}
.readmission-app .feature-list>div{padding:7px 0;border-bottom:1px solid var(--line)}
.readmission-app .feature-list>div:last-child{border:0}
.readmission-app dt{font-weight:660}
.readmission-app dd{margin:2px 0 0;color:var(--muted)}
.readmission-app .weight-insight{border-left:4px solid var(--teal);padding:16px 18px;background:#eaf3f1;margin:8px 0 20px}
.readmission-app .weight-insight .two-col{margin-bottom:12px}
.readmission-app .odds-card{display:flex;gap:13px;align-items:center;min-width:0}
.readmission-app .odds-card strong{font-size:32px;color:var(--teal-dark);white-space:nowrap}
.readmission-app .odds-card span{font-weight:600}
.readmission-app .recipe{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:16px}
.readmission-app .recipe>div{display:flex;flex-direction:column;background:#e9f2f1;border:1px solid var(--line);border-radius:9px;padding:15px;gap:5px}
.readmission-app .recipe span{color:var(--muted)}

.readmission-app .chart-measure{width:100%;min-width:0}
.readmission-app .chart{display:block;width:100%;height:auto;overflow:visible}
.readmission-app .chart text{font-family:inherit;fill:var(--ink);font-size:16px}
.readmission-app .axis-label{color:var(--muted);font-weight:550;margin:0 0 4px}
.readmission-app .legend{display:flex;gap:8px 18px;flex-wrap:wrap;margin:10px 0;color:var(--muted)}
.readmission-app .legend span{display:inline-flex;align-items:center;gap:8px}
.readmission-app .swatch{display:inline-block;width:16px;height:12px;border-radius:3px}
.readmission-app .predicted{background:var(--teal)}
.readmission-app .observed{background:var(--amber)}
.readmission-app .dash{display:inline-block;width:28px;border-top:2px dashed var(--ink)}
.readmission-app .dash.raw{border-color:#7c879a;border-top-style:dotted}
.readmission-app .dash.neutral{border-color:#75888a}
.readmission-app .track{height:14px;background:#e6eeee;border-radius:3px;overflow:hidden}
.readmission-app .fill{height:100%;border-radius:3px}
.readmission-app .bar-list{display:flex;flex-direction:column;gap:14px}
.readmission-app .bar-row{display:grid;grid-template-columns:108px minmax(0,1fr);gap:12px;align-items:center}
.readmission-app .bar-name{font-weight:630;display:flex;flex-direction:column}
.readmission-app .bar-name span{font-weight:400;color:var(--muted)}
.readmission-app .bar-line{display:grid;grid-template-columns:86px minmax(0,1fr) 71px;gap:7px;align-items:center;margin:4px 0}
.readmission-app .bar-line strong{text-align:right}
.readmission-app .bar-axis{display:flex;justify-content:space-between;margin:3px 78px 0 213px;color:var(--muted)}

.readmission-app label{font-weight:650;display:block}
.readmission-app input[type=range]{width:100%;accent-color:var(--teal);min-height:32px;margin:0;cursor:pointer}
.readmission-app button,.readmission-app select{font:inherit;border:1px solid #8ba1a2;border-radius:7px;background:#fff;color:var(--ink);padding:9px 12px;min-height:44px;cursor:pointer;max-width:100%}
.readmission-app select{-webkit-appearance:none;appearance:none;padding-right:40px;background-image:linear-gradient(45deg,transparent 50%,var(--ink) 50%),linear-gradient(135deg,var(--ink) 50%,transparent 50%);background-repeat:no-repeat;background-size:6px 6px;background-position:calc(100% - 21px) 50%,calc(100% - 15px) 50%}
.readmission-app button:hover:not(:disabled){background:var(--tint)}
.readmission-app button:disabled{opacity:.5;cursor:default}
.readmission-app .primary-button,.readmission-app .primary-button:hover:not(:disabled){background:var(--teal);color:#fff;border-color:var(--teal);font-weight:680}
.readmission-app .primary-button:hover:not(:disabled){background:var(--teal-dark)}
.readmission-app .button-row{display:flex;gap:8px}
.readmission-app .toolbar{display:flex;gap:12px 16px;justify-content:space-between;align-items:center;flex-wrap:wrap;margin-bottom:18px}
.readmission-app .toolbar h3,.readmission-app .toolbar p{margin:0}
.readmission-app .toolbar label,.readmission-app .group-picker{display:flex;gap:9px;align-items:center;flex-wrap:wrap}
.readmission-app .group-picker{margin-bottom:15px}
.readmission-app .callout{display:flex;flex-direction:column;gap:5px;background:var(--tint);border-left:4px solid var(--teal);padding:15px 17px;margin:12px 0}
.readmission-app .callout:last-child{margin-bottom:0}
.readmission-app .callout strong{color:var(--teal-dark);font-size:19px;line-height:1.3}
.readmission-app .checkpoint{display:grid;grid-template-columns:minmax(0,1fr) 250px;gap:20px;align-items:center;padding:14px 0}
.readmission-app .checkpoint-value{background:var(--tint);border-radius:9px;padding:15px;display:flex;flex-direction:column}
.readmission-app .checkpoint-value strong{font-size:27px}
.readmission-app .calibration-layout{display:grid;grid-template-columns:minmax(0,440px) minmax(0,1fr);gap:32px;align-items:center}
.readmission-app .calibration-summary>.stat{margin-bottom:14px}
.readmission-app .selected-group{display:flex;gap:5px 14px;flex-wrap:wrap;align-items:center;background:#eef5f4;padding:11px 12px;border-radius:7px}

.readmission-app .table-wrap{overflow-x:auto;max-width:100%;margin:12px 0 16px}
.readmission-app table{width:100%;border-collapse:collapse;line-height:1.35;text-align:left}
.readmission-app caption{text-align:left;font-weight:640;padding:0 0 10px}
.readmission-app th,.readmission-app td{padding:10px;border-bottom:1px solid var(--line);vertical-align:top}
.readmission-app thead th{background:#eaf1f1;font-weight:680}
.readmission-app tbody th{font-weight:550}
.readmission-app td{white-space:nowrap}
.readmission-app details{margin-top:15px;border-top:1px solid var(--line);padding-top:14px}
.readmission-app summary{cursor:pointer;color:var(--teal-dark);font-weight:650}

.readmission-app .notice{border-left:4px solid var(--amber);background:#fff8ee;color:#6b4015;padding:11px 14px;margin-bottom:15px}
.readmission-app .explorer-grid.wide{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,.85fr);grid-template-areas:"inputs live";gap:16px;align-items:start}
.readmission-app .wide .live{grid-area:live;top:10px}
.readmission-app .wide .input-panel{grid-area:inputs}
.readmission-app .live{position:-webkit-sticky;position:sticky;top:0;z-index:2}
.readmission-app .prediction{background:var(--dark);color:#e0eeee;border:1px solid #477077;border-radius:10px;padding:12px 14px;margin-bottom:12px}
.readmission-app .prediction-main{display:grid;grid-template-columns:minmax(0,1fr) 78px;gap:12px;align-items:center;line-height:1.35}
.readmission-app .prediction-value{display:flex;align-items:baseline;gap:0 10px;white-space:nowrap}
.readmission-app .prediction-value strong{font-size:32px;line-height:1.2;color:#beece1;letter-spacing:-.8px}
.readmission-app .baseline-key{display:flex;align-items:center;gap:8px}
.readmission-app .baseline-key i{flex:0 0 3px;height:16px;background:#fff}
.readmission-app .prob-track{position:relative;height:10px;background:#40616a;border-radius:5px;margin:10px 0 8px}
.readmission-app .prob-track>div{height:100%;background:#9fe3d4;border-radius:5px}
.readmission-app .prob-track>i{position:absolute;top:-4px;width:3px;height:18px;margin-left:-1px;background:#fff}
.readmission-app .status-line{margin:0;padding:2px 8px;border-radius:5px;line-height:1.4;background:#1d454f;color:#d4e7e7}
.readmission-app .status-line.warn{background:#ffe3bf;color:#5b3512;font-weight:650}
.readmission-app .wide .prediction{padding:18px}
.readmission-app .wide .prediction-main{grid-template-columns:minmax(0,1fr) 132px}
.readmission-app .wide .prediction-value strong{font-size:46px}
.readmission-app .wide .sigmoid-panel{padding:16px;margin-bottom:0}
.readmission-app .controls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 20px;margin-bottom:18px}
.readmission-app .control{min-width:0;padding:10px 0;border-bottom:1px solid var(--line)}
.readmission-app .control>label{display:flex;flex-direction:column;line-height:1.3}
.readmission-app .control>label strong{color:var(--teal-dark)}
.readmission-app .endpoints{display:flex;justify-content:space-between;color:var(--muted);line-height:1.3;white-space:nowrap}
.readmission-app .unusual-tag{color:#7a4513;font-weight:650}
.readmission-app .count-entry{position:relative;display:flex;gap:4px 8px;align-items:center;flex-wrap:wrap;margin-top:8px}
.readmission-app .count-entry label{font-weight:500}
.readmission-app .count-entry label.invalid{color:var(--error);font-weight:650}
.readmission-app .count-entry input{font:inherit;color:var(--ink);border:1px solid #8ba1a2;border-radius:6px;width:68px;min-height:40px;padding:4px 8px;background:#fff}
.readmission-app .count-entry input[aria-invalid=true]{border-color:var(--error);box-shadow:0 0 0 1px var(--error)}
.readmission-app .explorer-grid input,.readmission-app .explorer-grid button{scroll-margin-top:200px;scroll-margin-bottom:20px}
.readmission-app .explorer-grid.wide input,.readmission-app .explorer-grid.wide button{scroll-margin-top:20px}
.readmission-app .control-note{margin-top:14px}
.readmission-app .breakdown{margin-top:4px}
.readmission-app .outcome-control{display:flex;flex-direction:column;align-items:flex-start;gap:5px;margin:18px 0 12px}
.readmission-app .clean-list{padding-left:22px;margin:0}
.readmission-app .clean-list li{margin:0 0 11px}
.readmission-app footer{border-top:1px solid var(--line);padding:25px 0 30px;color:var(--muted);margin-top:20px}

@media (forced-colors:active){
  .readmission-app select{-webkit-appearance:auto;appearance:auto;background-image:none;padding-right:12px}
}
@container readmission (max-width:1160px){
  .readmission-app .wide .prediction-value{flex-direction:column}
}
@container readmission (max-width:980px){
  .readmission-app .two-col,.readmission-app .calibration-layout,.readmission-app .pattern-feature{grid-template-columns:minmax(0,1fr)}
  .readmission-app .recipe{grid-template-columns:repeat(2,minmax(0,1fr))}
  .readmission-app .calibration-layout{gap:20px}
}
@container readmission (max-width:860px){
  .readmission-app .hero{grid-template-columns:minmax(0,1fr);padding:28px;gap:24px}
}
@container readmission (max-width:680px){
  .readmission-app main{padding:15px 12px 0}
  .readmission-app .topbar-inner{padding:12px 14px}
  .readmission-app .hero{padding:22px;border-radius:12px}
  .readmission-app .hero-results{padding:16px}
  .readmission-app .hero-intro{font-size:18px}
  .readmission-app h1{letter-spacing:-.9px}
  .readmission-app h2{font-size:27px}
  .readmission-app .section-head p{font-size:17px}
  .readmission-app .panel{padding:15px}
  .readmission-app .panel.plain{padding:16px 2px}
  .readmission-app .pattern-feature{padding:16px}
  .readmission-app .stats-grid,.readmission-app .recipe,.readmission-app .split-legend,.readmission-app .baseline-layout,.readmission-app .checkpoint{grid-template-columns:minmax(0,1fr)}
  .readmission-app .stats-grid{gap:9px}
  .readmission-app .stat{padding:14px 16px}
  .readmission-app .formula.large{font-size:17px}
  .readmission-app .mini-stats .stat strong{font-size:21px}
  .readmission-app .bar-row{display:block;border-top:1px solid var(--line);padding-top:8px}
  .readmission-app .bar-name{flex-direction:row;gap:10px;justify-content:space-between}
  .readmission-app .bar-axis{margin-left:93px}
  .readmission-app .controls{gap:4px 14px}
  .readmission-app .control.full-row{grid-column:1/-1}
}
@container readmission (max-width:480px){
  .readmission-app .hero-groups{grid-template-columns:minmax(0,1fr);gap:16px}
  .readmission-app .hero-group{display:grid;grid-template-columns:96px minmax(0,1fr);gap:16px;align-items:center}
  .readmission-app .hero-group strong{margin-top:0}
}
@container readmission (max-width:420px){
  .readmission-app .prediction-value{flex-direction:column}
}
`;