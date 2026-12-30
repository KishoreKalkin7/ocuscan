import React, { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import ClinicalNavbar from '../components/ClinicalNavbar';
import FlowSteps from '../components/FlowSteps';
import FundusViewer from '../components/FundusViewer';
import { clearScan, loadResult } from '../services/scanSession';
import './Results.css';

// Plain-language verdict for the overall triage the server returns.
const VERDICTS = {
  'ROUTINE ANNUAL SCREENING': { text: 'Routine screening', tone: 'pass', next: 'No finding needs action now. Screen again in a year.' },
  'MONITORING / IMAGE REVIEW RECOMMENDED': { text: 'Review and monitor', tone: 'monitor', next: 'Have the photos reviewed and keep this patient under monitoring.' },
  'SPECIALIST REFERRAL RECOMMENDED': { text: 'Refer to a specialist', tone: 'refer', next: 'At least one finding meets a referral threshold.' },
  'PRIORITY CLINICAL EVALUATION': { text: 'Prompt specialist review', tone: 'refer', next: 'At least one finding needs prompt specialist review.' },
  'CRITICAL / EMERGENCY ACTION': { text: 'Urgent specialist review', tone: 'refer', next: 'At least one finding needs urgent review.' },
};

const LESION_TYPES = [
  { key: 'microaneurysms', label: 'Microaneurysms', colour: '#00b8d4' },
  { key: 'hemorrhages', label: 'Haemorrhages', colour: '#d7261e' },
  { key: 'hard_exudates', label: 'Hard exudates', colour: '#e0b400' },
  { key: 'cotton_wool_spots', label: 'Cotton-wool spots', colour: '#c03fc0' },
];

const EYES = [
  ['right', 'Right eye', 'OD'],
  ['left', 'Left eye', 'OS'],
];

const toneForLevel = (lvl) => (lvl == null ? 'none' : lvl >= 2 ? 'refer' : lvl === 1 ? 'monitor' : 'pass');

const fmt = (v, nd = 2) => {
  if (v == null || Number.isNaN(v)) return null;
  if (typeof v !== 'number') return String(v);
  if (Number.isInteger(v)) return String(v);
  return Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(nd);
};

function viewerLayers(vl, side) {
  const sfx = side === 'right' ? '_right' : '';
  const get = (k) => vl?.[`${k}${sfx}`] || null;
  // Swatches show the part of the photo each layer is about; the disc is on the nasal side.
  const discX = side === 'right' ? '90%' : '10%';
  return [
    { key: 'raw', label: 'Photo', src: get('raw_fundus'), swatch: `${discX} 46%` },
    {
      key: 'lesions', label: 'Lesions', src: get('lesion_overlay'), swatch: '50% 50%',
      legend: LESION_TYPES.map((t) => ({ colour: t.colour, label: t.label })),
    },
    { key: 'vessels', label: 'Vessels', src: get('vessel_overlay'), swatch: `${side === 'right' ? '78%' : '22%'} 30%`, legend: [{ colour: '#56c214', label: 'Traced vessel' }] },
    {
      key: 'av', label: 'Arteries and veins', src: get('av_overlay'), swatch: `${side === 'right' ? '96%' : '4%'} 62%`,
      legend: [{ colour: '#ff2a2a', label: 'Artery' }, { colour: '#2a5bff', label: 'Vein' }],
      note: 'White circles mark the measurement zone, 0.5 to 1 disc diameters from the disc.',
    },
    {
      key: 'disc', label: 'Optic disc and cup', src: get('optic_disc_overlay'), swatch: `${discX} 46%`,
      legend: [{ colour: '#3bd23b', label: 'Disc edge' }, { colour: '#ff2a2a', label: 'Cup edge' }, { colour: '#ffd23a', label: 'Rim' }],
    },
    {
      key: 'heart', label: 'Heatmap, heart output', src: get('gradcam_heart'),
      note: 'Warm areas raised the research network\u2019s heart output most. The network is uncalibrated.',
    },
    {
      key: 'kidney', label: 'Heatmap, kidney output', src: get('gradcam_kidney'),
      note: 'Warm areas raised the research network\u2019s kidney output most. The network is uncalibrated.',
    },
  ];
}

function LesionDots({ count, colour }) {
  const shown = Math.min(count || 0, 24);
  return (
    <span className="dots" aria-hidden="true">
      {Array.from({ length: shown }, (_, i) => <i key={i} style={{ background: colour }} />)}
      {count > shown && <span className="dots-more">+{count - shown}</span>}
    </span>
  );
}

function Finding({ title, tone, verdict, perEye, details, onShow, showLabel, defaultOpen }) {
  return (
    <details className="finding" data-tone={tone} open={defaultOpen}>
      <summary>
        <span className="finding-name">{title}</span>
        <span className={`tone tone-${tone} finding-verdict`}>{verdict}</span>
        <span className="finding-eyes">
          {EYES.map(([side, , code]) => (
            <span key={side}>
              <span className="eye-code">{code}</span> {perEye[side] ?? <span className="muted">not measurable</span>}
            </span>
          ))}
        </span>
      </summary>
      <div className="finding-body">
        {details}
        {onShow && (
          <button type="button" className="btn btn-quiet btn-small no-print" onClick={onShow}>
            {showLabel}
          </button>
        )}
      </div>
    </details>
  );
}

function RetinalModels({ risk }) {
  const models = risk?.retinal_models || [];
  if (!models.length) return null;
  return (
    <div className="retinal-models">
      <h4>From the photos</h4>
      {models.map((m) => (
        <p key={m.target} className="small">
          <strong>{m.probability_percent}%</strong> estimated probability of {m.label}.
          {' '}Validated on {m.dataset} ({m.n} patients, {m.positives} with {m.label}): AUC {m.auc}
          {' '}({m.auc_95ci[0]} to {m.auc_95ci[1]}), against {m.clinical_only_auc} from the clinical details alone.
          {' '}<span className="muted">{m.note}</span>
        </p>
      ))}
    </div>
  );
}

function ModelOutput({ risk }) {
  if (!risk?.model_output) return null;
  return (
    <p className="small risk-model">
      Research network output from the photos: <strong>{risk.model_output.percent}%</strong>. It is
      uncalibrated and not validated, so it is not used in this result.
    </p>
  );
}

const WHO_BANDS = [[5, 'below 5%'], [10, '5 to 10%'], [20, '10 to 20%'], [30, '20 to 30%'], [Infinity, '30% or more']];

function HeartPanel({ risk }) {
  if (!risk) return null;
  const tone = risk.label === 'HIGH' ? 'refer' : risk.label === 'MEDIUM' ? 'monitor' : risk.label ? 'pass' : 'none';
  const pct = risk.percent;
  return (
    <section className="risk" aria-label="Heart and circulation">
      <h3 className="risk-title">Heart attack or stroke</h3>
      {pct != null ? (
        <>
          <p className="risk-score">
            <span className="risk-number">{pct}</span>
            <span className="risk-unit">%</span>
            <span className="muted">over 10 years</span>
          </p>
          <p className={`tone tone-${tone}`}>{risk.band}</p>
          <div className="risk-scale" role="img" aria-label={`${pct}% on the WHO risk scale`}>
            {WHO_BANDS.map(([upper, label], i) => {
              const lower = i === 0 ? 0 : WHO_BANDS[i - 1][0];
              const here = pct >= lower && pct < upper;
              return <span key={label} data-band={i} data-here={here || undefined} title={label}>{here ? label : ''}</span>;
            })}
          </div>
        </>
      ) : (
        <p className={`tone tone-${tone} risk-na`}>{risk.label === 'HIGH' ? 'Already high risk' : 'Not calculated'}</p>
      )}
      <p className="small">{risk.explanation}</p>
      {risk.notes?.map((n) => <p key={n} className="small risk-missing">{n}</p>)}
      {risk.inputs_used?.length > 0 && (
        <p className="small muted">Uses {risk.inputs_used.join(', ')}. {risk.method_reference}.</p>
      )}
      <RetinalModels risk={risk} />
      <ModelOutput risk={risk} />
    </section>
  );
}

function KidneyPanel({ risk }) {
  if (!risk) return null;
  const tone = risk.label === 'HIGH' ? 'refer' : risk.label === 'MEDIUM' ? 'monitor' : 'pass';
  const items = risk.items || [];
  return (
    <section className="risk" aria-label="Kidney">
      <h3 className="risk-title">Chronic kidney disease</h3>
      <p className="risk-score">
        <span className="risk-number">{risk.score}</span>
        <span className="muted">of {risk.max_score} on SCORED</span>
      </p>
      <p className={`tone tone-${tone}`}>
        {risk.positive ? 'Screen positive' : risk.label === 'MEDIUM' ? 'Incomplete' : 'Screen negative'}
      </p>
      <p className="small muted">4 or more points is a positive screen.</p>
      <div className="scored-bar" role="img" aria-label={`SCORED ${risk.score} of 12, threshold 4`}>
        {Array.from({ length: risk.max_score || 12 }, (_, i) => (
          <span key={i} data-on={i < risk.score || undefined} data-maybe={(i >= risk.score && i < risk.could_reach) || undefined} data-threshold={i === 3 || undefined} />
        ))}
      </div>
      <ul className="risk-factors">
        {items.filter((it) => it.possible > 0).map((it) => (
          <li key={it.factor} data-state={it.answer == null ? 'unknown' : it.points > 0 ? 'yes' : 'no'}>
            <span>{it.factor}</span>
            <span>{it.answer == null ? 'not answered' : it.points > 0 ? `+${it.points}` : '0'}</span>
          </li>
        ))}
      </ul>
      <p className="small">{risk.explanation}</p>
      {risk.notes?.map((n) => <p key={n} className="small muted">{n} {risk.method_reference}.</p>)}
      <RetinalModels risk={risk} />
      <ModelOutput risk={risk} />
    </section>
  );
}

function Results() {
  const navigate = useNavigate();
  const [data, setData] = useState(null);
  const [viewEye, setViewEye] = useState('right');
  const [layer, setLayer] = useState('lesions');
  const [mode, setMode] = useState('full');

  useEffect(() => {
    let alive = true;
    // The report survives a page refresh (kept in the browser's IndexedDB).
    loadResult().then((res) => {
      if (!alive) return;
      if (!res) {
        navigate('/', { replace: true });
        return;
      }
      setData(res);
      const worse = res.ophthalmic_diagnoses?.diabetic_retinopathy?.worse_eye;
      if (worse === 'left' || worse === 'right') setViewEye(worse);
    });
    return () => { alive = false; };
  }, [navigate]);

  const layers = useMemo(() => viewerLayers(data?.visual_layers, viewEye), [data, viewEye]);

  if (!data) return null;

  const { triage_summary: triage, systemic_risk: systemic, ophthalmic_diagnoses: dx = {}, biomarkers = [], metadata = {} } = data;
  const dr = dx.diabetic_retinopathy || {};
  const gl = dx.glaucoma || {};
  const htn = dx.hypertensive_retinopathy || {};
  const verdict = VERDICTS[triage?.overall_status] || { text: triage?.overall_status || 'Screening report', tone: 'none', next: '' };
  const lesionsPerEye = data.lesion_breakdown?.per_eye || {};

  const reportDate = triage?.timestamp ? new Date(String(triage.timestamp).replace(' ', 'T')) : null;
  const dateText = reportDate && !Number.isNaN(reportDate.getTime())
    ? reportDate.toLocaleString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })
    : 'not recorded';

  const show = (layerKey, eye) => {
    setLayer(layerKey);
    if (eye === 'left' || eye === 'right') setViewEye(eye);
    setMode('full');
    document.getElementById('viewer')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  };

  const drives = [
    dr.urgency_level >= 1 && 'diabetic retinopathy',
    gl.urgency_level >= 1 && 'optic disc cupping',
    htn.urgency_level >= 1 && 'hypertensive signs',
    systemic?.heart_risk?.label === 'HIGH' && 'a high 10-year heart risk',
    systemic?.heart_risk?.label === 'MEDIUM' && 'a moderate 10-year heart risk',
    systemic?.kidney_risk?.positive && 'a positive kidney screen',
  ].filter(Boolean);

  const glTone = (gl.diagnosis_category || '').startsWith('Glaucoma suspect') ? 'refer'
    : (gl.diagnosis_category || '').startsWith('Borderline') ? 'monitor'
      : gl.measurable === false ? 'none' : 'pass';

  const handleScanAgain = async () => {
    await clearScan();
    navigate('/capture');
  };

  return (
    <>
      <ClinicalNavbar />
      <main className="page results">
        <FlowSteps current="report" />

        <header className="report-head">
          <div className="report-patient">
            <h1 className="sr-only">Screening report</h1>
            <p className="report-id">
              {metadata.patientId || 'Unnamed patient'}
              {metadata.is_demo && <span className="demo-tag">Demo record</span>}
            </p>
            <dl className="facts">
              <div><dt>Age</dt><dd>{metadata.age ?? 'not recorded'}</dd></div>
              <div><dt>Sex</dt><dd>{metadata.gender || 'not recorded'}</dd></div>
              <div><dt>Blood pressure</dt><dd>{metadata.blood_pressure || 'not recorded'}</dd></div>
              <div><dt>Diabetes</dt><dd>{metadata.diabetes ? (metadata.diabetes_type === 'type1' ? 'type 1' : metadata.diabetes_type === 'type2' ? 'type 2' : 'yes') : 'no'}</dd></div>
              <div><dt>Screened</dt><dd>{dateText}</dd></div>
            </dl>
          </div>
          <div className="report-actions no-print">
            <button type="button" className="btn btn-quiet" onClick={() => {
              document.querySelectorAll('details.finding').forEach((d) => { d.open = true; });
              window.print();
            }}>Print report</button>
            <button type="button" className="btn" onClick={handleScanAgain}>Screen another patient</button>
          </div>
        </header>

        <section className={`verdict verdict-${verdict.tone}`} aria-label="Overall result">
          <p className="verdict-text">{verdict.text}</p>
          <p className="verdict-why">
            {verdict.next}
            {drives.length > 0 && ` Driven by ${drives.join(', ').replace(/, ([^,]*)$/, ' and $1')}.`}
          </p>
          <p className="research-notice" role="note">
            <strong>Research use only.</strong>{' '}
            {data.intended_use || 'OcuScan is a research prototype, not a medical device. It is not cleared or approved by the FDA or any regulator and must not be used for diagnosis or treatment decisions.'}
            {metadata.is_demo && ' This is a demo record (sample photos or a demo profile).'}
          </p>
        </section>

        {Array.isArray(data.analysis_warnings) && data.analysis_warnings.length > 0 && (
          <section className="warnings" role="alert">
            <h2>Check before relying on this report</h2>
            <ul>
              {data.analysis_warnings.map((w) => <li key={w}>{w}</li>)}
            </ul>
          </section>
        )}

        <div className="report-grid">
          <div className="report-main">
            <section aria-labelledby="findings-title">
              <h2 id="findings-title" className="section-title">Eye findings</h2>
              <div className="findings">
                <Finding
                  title="Diabetic retinopathy"
                  tone={dr.dr_grade == null ? 'none' : toneForLevel(dr.dr_grade >= 2 ? 2 : dr.dr_grade)}
                  verdict={dr.dr_grade == null ? 'Not gradable' : `Grade ${dr.dr_grade}, ${dr.dr_stage_name}`}
                  perEye={Object.fromEntries(EYES.map(([side]) => {
                    const g = dr.per_eye?.[side]?.dr_grade;
                    return [side, g == null ? null : `grade ${g}`];
                  }))}
                  defaultOpen
                  showLabel="Show lesions on the image"
                  onShow={() => show('lesions', dr.worse_eye)}
                  details={(
                    <>
                      {dr.grading_basis && <p>{dr.grading_basis}</p>}
                      <table className="lesion-table">
                        <thead>
                          <tr><th scope="col">Lesion</th>{EYES.map(([side, name, code]) => <th key={side} scope="col">{name} <span className="eye-code">{code}</span></th>)}</tr>
                        </thead>
                        <tbody>
                          {LESION_TYPES.map((t) => (
                            <tr key={t.key}>
                              <th scope="row">{t.label}</th>
                              {EYES.map(([side]) => {
                                const n = lesionsPerEye[side]?.[`${t.key}_count`];
                                return (
                                  <td key={side}>
                                    <span className="lesion-n">{n ?? 'n/a'}</span>
                                    <LesionDots count={n} colour={t.colour} />
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                      <dl className="kv">
                        <div><dt>Suggested next step</dt><dd>{dr.recommendation || 'None given'}</dd></div>
                        <div><dt>Urgency</dt><dd>{dr.clinical_urgency || 'None given'}</dd></div>
                        <div><dt>Suggested ICD-10 code</dt><dd>{dr.icd10_code || 'None'}{dr.icd10_note && <span className="muted"> {dr.icd10_note}</span>}</dd></div>
                      </dl>
                      {dr.limitations?.length > 0 && <p className="small muted">Limits: {dr.limitations.join(' ')}</p>}
                    </>
                  )}
                />
                <Finding
                  title="Glaucoma suspect"
                  tone={glTone}
                  verdict={gl.diagnosis_category || 'Not assessed'}
                  perEye={Object.fromEntries(EYES.map(([side]) => {
                    const v = gl.per_eye?.[side]?.vertical_cup_to_disc_ratio;
                    return [side, v == null ? null : `cup/disc ${fmt(v)}`];
                  }))}
                  showLabel="Show the optic disc on the image"
                  onShow={() => show('disc', gl.worse_eye)}
                  details={(
                    <>
                      <dl className="kv">
                        <div><dt>Vertical cup-to-disc ratio</dt><dd>{fmt(gl.vertical_cup_to_disc_ratio) ?? 'not measurable'}{gl.vcdr_thresholds_used && <span className="muted"> (refer at {gl.vcdr_thresholds_used.refer} or above)</span>}</dd></div>
                        {gl.vcdr_asymmetry != null && <div><dt>Difference between eyes</dt><dd>{fmt(gl.vcdr_asymmetry)} <span className="muted">(0.2 or more is a warning sign)</span></dd></div>}
                        <div><dt>ISNT rule</dt><dd>{gl.isnt_rule_compliant == null ? 'not assessed' : gl.isnt_rule_compliant ? 'followed' : 'not followed (a supporting sign only)'}</dd></div>
                        <div><dt>Suggested next step</dt><dd>{gl.recommendation || 'None given'}</dd></div>
                        <div><dt>Urgency</dt><dd>{gl.clinical_urgency || 'None given'}</dd></div>
                      </dl>
                    </>
                  )}
                />
                <Finding
                  title="Hypertensive signs"
                  tone={toneForLevel(htn.urgency_level)}
                  verdict={htn.stage_name || 'Not assessed'}
                  perEye={Object.fromEntries(EYES.map(([side]) => {
                    const v = htn.per_eye?.[side]?.estimated_avr_ratio;
                    return [side, v == null ? null : `artery/vein ${fmt(v)}`];
                  }))}
                  showLabel="Show arteries and veins on the image"
                  onShow={() => show('av', htn.worse_eye)}
                  details={(
                    <>
                      {htn.findings?.length > 0 && <ul className="plain-list">{htn.findings.map((f) => <li key={f}>{f}</li>)}</ul>}
                      <dl className="kv">
                        <div><dt>Artery-to-vein ratio</dt><dd>{fmt(htn.estimated_avr_ratio) ?? 'not measurable'} <span className="muted">(usual range about 0.67 to 0.75{htn.avr_quality ? `; measurement quality ${htn.avr_quality}` : ''})</span></dd></div>
                        <div><dt>Suggested next step</dt><dd>{htn.recommendation || 'None given'}</dd></div>
                        <div><dt>Urgency</dt><dd>{htn.clinical_urgency || 'None given'}</dd></div>
                      </dl>
                      {htn.not_assessed?.length > 0 && <p className="small muted">Not assessed: {htn.not_assessed.join('; ')}.</p>}
                    </>
                  )}
                />
              </div>
            </section>

            <section aria-labelledby="systemic-title" className="systemic">
              <h2 id="systemic-title" className="section-title">Heart and kidney risk</h2>
              <p className="muted small systemic-intro">
                Calculated from the patient details with published, validated scores: the WHO 2019
                cardiovascular risk model and the SCORED kidney questionnaire. They do not use the photos.
              </p>
              <div className="risk-pair">
                <HeartPanel risk={systemic?.heart_risk} />
                <KidneyPanel risk={systemic?.kidney_risk} />
              </div>
            </section>

            <section aria-labelledby="measure-title">
              <h2 id="measure-title" className="section-title">Measurements</h2>
              <div className="table-scroll">
                <table className="measure-table">
                  <thead>
                    <tr>
                      <th scope="col">Measurement</th>
                      <th scope="col">Right eye <span className="eye-code">OD</span></th>
                      <th scope="col">Left eye <span className="eye-code">OS</span></th>
                      <th scope="col">Reference</th>
                      <th scope="col">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {biomarkers.map((b) => {
                      const both = b.value_left !== undefined || b.value_right !== undefined;
                      const status = (b.status || '').toLowerCase();
                      const tone = /normal|clear|within/.test(status) ? 'pass' : /not|unavailable/.test(status) ? 'none' : 'monitor';
                      return (
                        <tr key={b.parameter}>
                          <th scope="row">{b.parameter}<span className="muted small measure-note">{b.significance}</span></th>
                          {both ? (
                            <>
                              <td>{fmt(b.value_right) ?? <span className="muted">n/a</span>}</td>
                              <td>{fmt(b.value_left) ?? <span className="muted">n/a</span>}</td>
                            </>
                          ) : <td colSpan={2}>{b.value}</td>}
                          <td className="muted">{b.reference_range}</td>
                          <td><span className={`tone tone-${tone}`}>{b.status}</span></td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          </div>

          <aside className="report-viewer" id="viewer" aria-label="Image viewer">
            <FundusViewer
              layers={layers}
              value={layer}
              onChange={setLayer}
              mode={mode}
              arc={false}
              stacked
              lensRadius={20}
              label="Show"
              stageLabel={`${viewEye === 'right' ? 'Right' : 'Left'} eye`}
              headerControls={(
                <>
                  <fieldset className="segmented segmented-sm" aria-label="Eye">
                    {EYES.map(([side, name, code]) => (
                      <label key={side}>
                        <input type="radio" name="view-eye" checked={viewEye === side} onChange={() => setViewEye(side)} />
                        <span>{name} {code}</span>
                      </label>
                    ))}
                  </fieldset>
                  <fieldset className="segmented segmented-sm" aria-label="View">
                    {[['full', 'Whole image'], ['lens', 'Lens']].map(([m, l]) => (
                      <label key={m}>
                        <input type="radio" name="view-mode" checked={mode === m} onChange={() => setMode(m)} />
                        <span>{l}</span>
                      </label>
                    ))}
                  </fieldset>
                </>
              )}
            />
          </aside>
        </div>
      </main>
    </>
  );
}

export default Results;
