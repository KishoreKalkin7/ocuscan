import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import ClinicalNavbar from '../components/ClinicalNavbar';
import { clearScan, loadResult } from '../services/scanSession';
import './Pages.css';

function Results() {
  const navigate = useNavigate();
  const [data, setData] = useState(null);
  const [activeTab, setActiveTab] = useState('pathologies');
  const [activeLayer, setActiveLayer] = useState('vessels');
  const [camTask, setCamTask] = useState('heart');
  const [viewEye, setViewEye] = useState('left');
  
  // Radial gauge animated offsets (Circumference 2 * PI * 45 = 283)
  const CIRC = 283;
  const [heartOffset, setHeartOffset] = useState(283);
  const [kidneyOffset, setKidneyOffset] = useState(283);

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

      // Animate radial gauges after component mounts
      setTimeout(() => {
        if (res.systemic_risk?.heart_risk?.score) {
          const hScore = res.systemic_risk.heart_risk.score / 100;
          setHeartOffset(CIRC - hScore * CIRC);
        }
        if (res.systemic_risk?.kidney_risk?.score) {
          const kScore = res.systemic_risk.kidney_risk.score / 100;
          setKidneyOffset(CIRC - kScore * CIRC);
        }
      }, 300);
    });
    return () => { alive = false; };
  }, [navigate]);

  if (!data) return null;

  const { triage_summary, systemic_risk, ophthalmic_diagnoses, biomarkers, visual_layers, metadata, lesion_breakdown } = data;
  const dr = ophthalmic_diagnoses?.diabetic_retinopathy || {};
  const glaucoma = ophthalmic_diagnoses?.glaucoma || {};
  const htn = ophthalmic_diagnoses?.hypertensive_retinopathy || {};

  const getLayerImage = () => {
    if (!visual_layers) return null;
    const sfx = viewEye === 'right' ? '_right' : '';
    switch (activeLayer) {
      case 'gradcam': {
        const key = `gradcam_${camTask}${viewEye === 'right' ? '_right' : ''}`;
        return visual_layers[key] || null;
      }
      case 'av':
        return visual_layers[`av_overlay${sfx}`] || null;
      case 'vessels':
        return visual_layers[`vessel_overlay${sfx}`] || null;
      case 'disc':
        return visual_layers[`optic_disc_overlay${sfx}`] || null;
      case 'lesions':
        return visual_layers[`lesion_overlay${sfx}`] || null;
      case 'raw':
      default:
        return visual_layers[`raw_fundus${sfx}`] || null;
    }
  };

  const handlePrint = () => {
    window.print();
  };

  const handleScanAgain = async () => {
    await clearScan();
    navigate('/capture');
  };

  const reportDate = triage_summary?.timestamp
    ? new Date(String(triage_summary.timestamp).replace(' ', 'T'))
    : null;

  return (
    <>
      <ClinicalNavbar />
      <div className="screen">
        <div className="results-workstation">
          
          {/* Top Triage Banner */}
          <div className="triage-banner">
            <div className="triage-status-block">
              <span className={`triage-badge ${triage_summary?.badge || 'NORMAL'}`}>
                {triage_summary?.badge || 'NORMAL TRIAGE'}
              </span>
              <div>
                <h1 className="triage-title">
                  {triage_summary?.overall_status || 'Screening report'}
                </h1>
                <p className="triage-meta">
                  Patient ID: <strong>{metadata?.patientId || '—'}</strong> • Age: <strong>{metadata?.age}</strong> ({metadata?.gender}) • BP: <strong>{metadata?.blood_pressure || 'not recorded'}</strong> • Diabetes: <strong>{metadata?.diabetes ? 'Positive' : 'None'}</strong> • Date: <strong>{reportDate && !Number.isNaN(reportDate.getTime()) ? reportDate.toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : 'not recorded'}</strong>
                </p>
              </div>
            </div>

            <div style={{ display: 'flex', gap: '12px' }}>
              <button className="btn-outline-glass" onClick={() => navigate('/history')} title="View Patient Archive">
                📋 Patient Archive
              </button>
              <button className="btn-outline-glass" onClick={handlePrint} title="Print, or save as PDF from the print dialog">
                📄 Print report
              </button>
              <button className="btn-primary-glow" onClick={handleScanAgain}>
                + New Patient Scan
              </button>
            </div>
          </div>
          <p className="research-notice" role="note">
            <strong>Research use only.</strong> {data.intended_use || 'OcuScan is a research prototype, not a medical device. It is not cleared or approved by the FDA or any regulator and must not be used for diagnosis or treatment decisions.'}
            {metadata?.is_demo && ' This is a demo record (sample photos or a demo profile).'}
          </p>
          {Array.isArray(data.analysis_warnings) && data.analysis_warnings.length > 0 && (
            <div role="alert" style={{ background: 'rgba(245, 158, 11, 0.12)', border: '1px solid var(--amber-warning)', borderRadius: '12px', padding: '12px 16px', margin: '0 0 16px', fontSize: '13px' }}>
              <strong style={{ color: 'var(--amber-warning)' }}>Check before relying on this report:</strong>
              <ul style={{ margin: '6px 0 0 18px' }}>
                {data.analysis_warnings.map((w) => <li key={w}>{w}</li>)}
              </ul>
            </div>
          )}

          {/* Workstation Navigation Tabs */}
          <div className="workstation-tabs">
            <button
              className={`tab-btn ${activeTab === 'pathologies' ? 'active' : ''}`}
              onClick={() => setActiveTab('pathologies')}
            >
              👁 Ophthalmic Diagnoses (3 Conditions)
            </button>
            <button
              className={`tab-btn ${activeTab === 'systemic' ? 'active' : ''}`}
              onClick={() => setActiveTab('systemic')}
            >
              ❤️ Systemic Health (Cardio & Renal)
            </button>
            <button
              className={`tab-btn ${activeTab === 'inspector' ? 'active' : ''}`}
              onClick={() => setActiveTab('inspector')}
            >
              🔬 Multi-Layer Image Inspector
            </button>
            <button
              className={`tab-btn ${activeTab === 'biomarkers' ? 'active' : ''}`}
              onClick={() => setActiveTab('biomarkers')}
            >
              📊 Biomarkers & Reference Matrix
            </button>
          </div>

          {/* TAB 1: Ophthalmic Pathologies */}
          {activeTab === 'pathologies' && (
            <div className="diseases-grid">
              
              {/* Card 1: Diabetic Retinopathy */}
              <div className="disease-card">
                <div>
                  <div className="disease-card-header">
                    <div>
                      <span style={{ fontSize: '20px', marginRight: '6px' }}>🩸</span>
                      <strong className="disease-name">Diabetic Retinopathy</strong>
                    </div>
                    <span className="icd-tag" title={dr.icd10_note || ''}>ICD-10: {dr.icd10_code || 'None'}</span>
                  </div>

                  <span className={`grade-badge-lg grade-${dr.dr_grade !== undefined ? dr.dr_grade : 0}`}>
                    ICDR Grade {dr.dr_grade ?? '—'}: {dr.dr_stage_name || 'Not graded'}
                  </span>

                  <p className="disease-desc">
                    {dr.dr_grade > 0
                      ? `Microvascular changes detected. Total lesions: ${lesion_breakdown?.total_lesion_count || 0} (MAs: ${lesion_breakdown?.microaneurysms_count || 0}, Hemorrhages: ${lesion_breakdown?.hemorrhages_count || 0}, Exudates: ${lesion_breakdown?.hard_exudates_count || 0}, CWS: ${lesion_breakdown?.cotton_wool_spots_count || 0}).`
                      : 'No microaneurysms, haemorrhages or exudates detected.'}
                  </p>
                  {dr.per_eye && (
                    <p className="disease-desc" style={{ fontSize: '12px' }}>
                      OS (left): <strong>{dr.per_eye.left.dr_grade != null ? `Grade ${dr.per_eye.left.dr_grade}` : 'ungradable'}</strong> · OD (right): <strong>{dr.per_eye.right.dr_grade != null ? `Grade ${dr.per_eye.right.dr_grade}` : 'ungradable'}</strong>
                      {dr.worse_eye && <span style={{ color: 'var(--text-muted)' }}> · report follows the {dr.worse_eye} eye</span>}
                    </p>
                  )}
                  {dr.grading_basis && (
                    <p className="disease-desc" style={{ fontSize: '12px' }}>Basis: {dr.grading_basis}</p>
                  )}
                  {dr.icd10_note && (
                    <p className="disease-desc" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{dr.icd10_note}</p>
                  )}
                  {Array.isArray(dr.limitations) && dr.limitations.length > 0 && (
                    <p className="disease-desc" style={{ fontSize: '11px', color: 'var(--amber-warning)' }}>
                      Limits: {dr.limitations.join(' ')}
                    </p>
                  )}
                </div>

                <div className="clinical-rec-box">
                  <strong>Suggested next step: </strong>
                  {dr.recommendation || '—'}
                  <div style={{ marginTop: '4px', fontSize: '11px', color: 'var(--cyan-primary)' }}>
                    Urgency: {dr.clinical_urgency || '—'}
                  </div>
                </div>
              </div>

              {/* Card 2: Glaucoma Suspect */}
              <div className="disease-card">
                <div>
                  <div className="disease-card-header">
                    <div>
                      <span style={{ fontSize: '20px', marginRight: '6px' }}>👁</span>
                      <strong className="disease-name">Glaucoma Suspect</strong>
                    </div>
                    <span className="icd-tag" title={glaucoma.icd10_note || ''}>ICD-10: {glaucoma.icd10_code || 'None'}</span>
                  </div>

                  <span className={`grade-badge-lg ${glaucoma.vertical_cup_to_disc_ratio == null ? 'grade-1' : glaucoma.vertical_cup_to_disc_ratio >= 0.7 ? 'grade-3' : glaucoma.vertical_cup_to_disc_ratio >= 0.6 ? 'grade-2' : 'grade-0'}`}>
                    {glaucoma.diagnosis_category || 'Not assessed'}
                  </span>

                  <p className="disease-desc">
                    Cup-to-Disc Ratio (CDR): <strong>{glaucoma.cup_to_disc_ratio ?? 'Not measurable'}</strong> | Vertical CDR: <strong>{glaucoma.vertical_cup_to_disc_ratio ?? 'Not measurable'}</strong>
                    <br />
                    {glaucoma.per_eye && (<>VCDR OS (left): <strong>{glaucoma.per_eye.left.vertical_cup_to_disc_ratio ?? 'not measurable'}</strong> · OD (right): <strong>{glaucoma.per_eye.right.vertical_cup_to_disc_ratio ?? 'not measurable'}</strong>{glaucoma.vcdr_asymmetry != null && <> · difference {glaucoma.vcdr_asymmetry}</>}<br /></>)}
                    ISNT Rule: <strong style={{ color: glaucoma.isnt_rule_compliant == null ? 'var(--text-muted)' : glaucoma.isnt_rule_compliant ? 'var(--emerald-success)' : 'var(--amber-warning)' }}>
                      {glaucoma.isnt_rule_compliant == null ? 'Not assessed' : glaucoma.isnt_rule_compliant ? '✓ Followed (I ≥ S ≥ N ≥ T)' : '⚠ Not followed (supporting sign only)'}
                    </strong>
                  </p>
                </div>

                <div className="clinical-rec-box">
                  <strong>Suggested next step: </strong>
                  {glaucoma.recommendation || '—'}
                  <div style={{ marginTop: '4px', fontSize: '11px', color: 'var(--cyan-primary)' }}>
                    Urgency: {glaucoma.clinical_urgency || '—'}
                  </div>
                </div>
              </div>

              {/* Card 3: Hypertensive Retinopathy */}
              <div className="disease-card">
                <div>
                  <div className="disease-card-header">
                    <div>
                      <span style={{ fontSize: '20px', marginRight: '6px' }}>🩺</span>
                      <strong className="disease-name">Hypertensive Retinopathy</strong>
                    </div>
                    <span className="icd-tag">ICD-10: {htn.icd10_code || 'None'}</span>
                  </div>

                  <span className={`grade-badge-lg grade-${htn.kwb_grade ?? 1}`}>
                    {htn.kwb_grade != null ? `KWB Grade ${htn.kwb_grade}: ` : ''}{htn.stage_name || 'Not assessed'}
                  </span>

                  <p className="disease-desc">
                    Arteriole-to-Venule Ratio (estimated): {htn.per_eye ? (<>OS <strong>{htn.per_eye.left.estimated_avr_ratio ?? 'not measurable'}</strong> · OD <strong>{htn.per_eye.right.estimated_avr_ratio ?? 'not measurable'}</strong></>) : <strong>{htn.estimated_avr_ratio ?? 'not measurable'}</strong>} (usual range about 0.67–0.75).
                    {Array.isArray(htn.not_assessed) && <><br /><span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Not assessed: {htn.not_assessed.join('; ')}.</span></>}
                    <br />
                    {htn.cardiovascular_risk_summary || 'Vascular caliber and branching architecture remain within normal limits.'}
                  </p>
                </div>

                <div className="clinical-rec-box">
                  <strong>Suggested next step: </strong>
                  {htn.recommendation || 'Regular blood pressure monitoring recommended.'}
                  <div style={{ marginTop: '4px', fontSize: '11px', color: 'var(--cyan-primary)' }}>
                    Urgency: {htn.clinical_urgency || '—'}
                  </div>
                </div>
              </div>

            </div>
          )}

          {/* TAB 2: Systemic Health (Cardio & Renal) */}
          {activeTab === 'systemic' && (
            <div className="systemic-grid">
              
              {[
                { key: 'heart', risk: systemic_risk?.heart_risk, offset: heartOffset, icon: '❤️', title: 'Cardiovascular Risk Factors' },
                { key: 'kidney', risk: systemic_risk?.kidney_risk, offset: kidneyOffset, icon: '🫘', title: 'Kidney Disease Risk Factors' },
              ].map(({ key, risk, offset, icon, title }) => (
                <div className="systemic-card" key={key}>
                  <div className="radial-gauge-wrap">
                    <svg className="radial-gauge-svg" viewBox="0 0 100 100">
                      <circle className="gauge-circle-bg" cx="50" cy="50" r="45" />
                      <circle
                        className="gauge-circle-val"
                        cx="50" cy="50" r="45"
                        strokeDasharray={CIRC}
                        strokeDashoffset={offset}
                        stroke={risk?.label === 'HIGH' ? 'var(--rose-danger)' : risk?.label === 'MEDIUM' ? 'var(--amber-warning)' : 'var(--emerald-success)'}
                      />
                    </svg>
                    <div className="gauge-number">
                      {risk?.score ?? '—'}
                      <span style={{ fontSize: '10px', display: 'block', color: 'var(--text-muted)', fontWeight: '600', letterSpacing: '0.05em' }}>
                        OF 100
                      </span>
                    </div>
                  </div>

                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
                      <span style={{ fontSize: '24px' }}>{icon}</span>
                      <h3 style={{ fontFamily: 'var(--font-heading)', fontSize: '20px', fontWeight: '700' }}>
                        {title}
                      </h3>
                    </div>

                    <span className={`grade-badge-lg ${risk?.label === 'HIGH' ? 'grade-4' : risk?.label === 'MEDIUM' ? 'grade-2' : 'grade-0'}`} style={{ marginBottom: '10px' }}>
                      {risk?.label} RISK-FACTOR BURDEN
                    </span>

                    <p style={{ fontSize: '14px', color: 'var(--text-main)', lineHeight: '1.6', marginBottom: '8px' }}>
                      {risk?.explanation}
                    </p>

                    {Array.isArray(risk?.factors) && (
                      <ul style={{ fontSize: '12px', color: 'var(--text-muted)', margin: '0 0 8px 16px' }}>
                        {risk.factors.length === 0 && <li>No risk factors recorded.</li>}
                        {risk.factors.map((f) => (
                          <li key={f.factor}>{f.factor}: +{f.points}</li>
                        ))}
                      </ul>
                    )}
                    {risk?.missing_inputs?.length > 0 && (
                      <p style={{ fontSize: '12px', color: 'var(--amber-warning)', marginBottom: '8px' }}>
                        Not provided: {risk.missing_inputs.join(', ')}.
                      </p>
                    )}

                    {risk?.model_output && (
                      <div style={{ fontSize: '12px', color: 'var(--text-muted)', borderTop: '1px solid var(--border-subtle)', paddingTop: '8px' }}>
                        AI model output (research only): <strong style={{ color: 'var(--text-main)' }}>{risk.model_output.percent}%</strong>
                        {' '}· uncalibrated · inputs: {risk.model_output.inputs_used?.join(', ')}
                        <div style={{ marginTop: '4px' }}>{risk.model_output.note}</div>
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* TAB 3: Multi-Layer Image Inspector */}
          {activeTab === 'inspector' && (
            <div className="layer-viewer-container">
              <div className="viewer-toolbar">
                <div>
                  <h3 style={{ fontFamily: 'var(--font-heading)', fontSize: '18px', fontWeight: '700' }}>
                    Clinical Multi-Layer Visual Inspector
                  </h3>
                  <p style={{ fontSize: '13px', color: 'var(--text-muted)' }}>
                    Toggle segmented anatomical layers and deep learning attention heatmaps.
                  </p>
                </div>

                <div className="layer-toggle-group">
                  <button
                    className={`layer-btn ${activeLayer === 'vessels' ? 'active' : ''}`}
                    onClick={() => setActiveLayer('vessels')}
                  >
                    🌿 Vessel Network
                  </button>
                  <button
                    className={`layer-btn ${activeLayer === 'disc' ? 'active' : ''}`}
                    onClick={() => setActiveLayer('disc')}
                  >
                    🎯 Optic Disc & Cup
                  </button>
                  <button
                    className={`layer-btn ${activeLayer === 'lesions' ? 'active' : ''}`}
                    onClick={() => setActiveLayer('lesions')}
                  >
                    🔴 Detected Lesions
                  </button>
                  <button
                    className={`layer-btn ${activeLayer === 'av' ? 'active' : ''}`}
                    onClick={() => setActiveLayer('av')}
                  >
                    🩸 Arteries / Veins
                  </button>
                  <button
                    className={`layer-btn ${activeLayer === 'gradcam' ? 'active' : ''}`}
                    onClick={() => setActiveLayer('gradcam')}
                  >
                    🔥 AI Heatmap
                  </button>
                  <button
                    className={`layer-btn ${activeLayer === 'raw' ? 'active' : ''}`}
                    onClick={() => setActiveLayer('raw')}
                  >
                    👁️ Raw Photo
                  </button>
                </div>
              </div>

              <div className="layer-toggle-group" style={{ marginBottom: '12px' }}>
                {[['left', 'Left eye (OS)'], ['right', 'Right eye (OD)']].map(([k, label]) => (
                  <button key={k} className={`layer-btn ${viewEye === k ? 'active' : ''}`} onClick={() => setViewEye(k)}>{label}</button>
                ))}
                {activeLayer === 'gradcam' && [['heart', 'Heart output'], ['kidney', 'Kidney output']].map(([k, label]) => (
                  <button key={k} className={`layer-btn ${camTask === k ? 'active' : ''}`} onClick={() => setCamTask(k)}>{label}</button>
                ))}
              </div>

              <div style={{ padding: '8px 16px', background: 'rgba(255,255,255,0.03)', borderRadius: '8px', marginBottom: '12px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: '13px', color: 'var(--accent-teal)', fontWeight: '600' }}>
                  {activeLayer === 'vessels' && '🌿 Displaying Segmented Retinal Vascular Network overlaid in vivid green directly on fundus image'}
                  {activeLayer === 'disc' && '🎯 Displaying Optic Disc (Green) and Cup (Red) boundaries with Neuroretinal Rim (Yellow)'}
                  {activeLayer === 'lesions' && '🔴 Displaying Multi-Class Lesions (Cyan: MAs, Red: Hemorrhages, Yellow: Hard Exudates, Magenta: CWS)'}
                  {activeLayer === 'gradcam' && `🔥 GradCAM for the network's ${camTask} output, ${viewEye} eye (warm = regions that most increased the output; computed with the patient's other eye, age and sex)`}
 {activeLayer === 'av' && `🩸 Vessels measured for the artery/vein ratio, ${viewEye} eye (red: arteries, blue: veins; white circles: measurement zone 0.5-1 disc diameters from the disc)`}
                  {activeLayer === 'raw' && '👁️ Displaying Original Photographic Fundus Image (Click buttons above to see lines overlaid)'}
                </span>
                <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                  Layer: {activeLayer.toUpperCase()}
                </span>
              </div>

              <div className="viewer-stage">
                {getLayerImage() ? (
                  <img
                    src={getLayerImage()}
                    alt={`Retinal layer: ${activeLayer}`}
                  />
                ) : (
                  <p style={{ color: 'var(--text-muted)', padding: '40px' }}>This layer is not available for this report.</p>
                )}
              </div>

              <div className="viewer-legend">
                <div className="legend-item">
                  <span className="legend-dot" style={{ background: '#00ffff' }}></span>
                  <span>Cyan: Microaneurysms</span>
                </div>
                <div className="legend-item">
                  <span className="legend-dot" style={{ background: '#ff0000' }}></span>
                  <span>Red: Hemorrhages</span>
                </div>
                <div className="legend-item">
                  <span className="legend-dot" style={{ background: '#ffff00' }}></span>
                  <span>Yellow: Hard Exudates</span>
                </div>
                <div className="legend-item">
                  <span className="legend-dot" style={{ background: '#ff00ff' }}></span>
                  <span>Magenta: Cotton Wool Spots</span>
                </div>
                <div className="legend-item">
                  <span className="legend-dot" style={{ background: '#06b6d4' }}></span>
                  <span>Teal: Optic Disc / Cup Contour</span>
                </div>
              </div>
            </div>
          )}

          {/* TAB 4: Quantitative Biomarkers Matrix */}
          {activeTab === 'biomarkers' && (
            <div className="biomarker-table-wrap">
              <div style={{ marginBottom: '18px' }}>
                <h3 style={{ fontFamily: 'var(--font-heading)', fontSize: '18px', fontWeight: '700' }}>
                  Extracted Ophthalmic Biomarkers vs. Reference Standards
                </h3>
                <p style={{ fontSize: '13px', color: 'var(--text-muted)' }}>
                  Clinically quantified morphometrics derived from vessel segmentation and optic nerve geometry.
                </p>
              </div>

              <table className="biomarker-table">
                <thead>
                  <tr>
                    <th>Clinical Parameter</th>
                    <th>Category</th>
                    <th>Measured Value</th>
                    <th>Reference Range</th>
                    <th>Clinical Status</th>
                    <th>Physiological Significance</th>
                  </tr>
                </thead>
                <tbody>
                  {biomarkers && biomarkers.map((item, idx) => (
                    <tr key={idx}>
                      <td><strong>{item.parameter}</strong></td>
                      <td style={{ color: 'var(--text-muted)' }}>{item.category}</td>
                      <td style={{ fontFamily: 'var(--font-mono)', fontWeight: '600', color: 'var(--cyan-primary)' }}>
                        {item.value}
                      </td>
                      <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
                        {item.reference_range}
                      </td>
                      <td>
                        <span className={`status-pill ${item.status}`}>
                          {item.status}
                        </span>
                      </td>
                      <td style={{ fontSize: '13px', color: 'var(--text-muted)' }}>
                        {item.significance}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

        </div>
      </div>
    </>
  );
}

export default Results;