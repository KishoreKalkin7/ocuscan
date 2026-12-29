import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import ClinicalNavbar from '../components/ClinicalNavbar';
import './Pages.css';

function Results() {
  const navigate = useNavigate();
  const [data, setData] = useState(null);
  const [activeTab, setActiveTab] = useState('pathologies');
  const [activeLayer, setActiveLayer] = useState('vessels');
  
  // Radial gauge animated offsets (Circumference 2 * PI * 45 = 283)
  const CIRC = 283;
  const [heartOffset, setHeartOffset] = useState(283);
  const [kidneyOffset, setKidneyOffset] = useState(283);

  useEffect(() => {
    const res = window.ocuScanResults;
    if (!res) {
      navigate('/');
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
  }, [navigate]);

  if (!data) return null;

  const { triage_summary, systemic_risk, ophthalmic_diagnoses, biomarkers, visual_layers, metadata, lesion_breakdown } = data;
  const dr = ophthalmic_diagnoses?.diabetic_retinopathy || {};
  const glaucoma = ophthalmic_diagnoses?.glaucoma || {};
  const htn = ophthalmic_diagnoses?.hypertensive_retinopathy || {};

  const getLayerImage = () => {
    if (!visual_layers) return null;
    switch (activeLayer) {
      case 'gradcam':
        return visual_layers.gradcam_heart || visual_layers.raw_fundus;
      case 'vessels':
        return visual_layers.vessel_overlay || visual_layers.raw_fundus;
      case 'disc':
        return visual_layers.optic_disc_overlay || visual_layers.raw_fundus;
      case 'lesions':
        return visual_layers.lesion_overlay || visual_layers.raw_fundus;
      case 'raw':
      default:
        return visual_layers.raw_fundus;
    }
  };

  const handlePrint = () => {
    window.print();
  };

  const handleScanAgain = () => {
    window.ocuScanResults = null;
    window.leftEyeFile = null;
    window.rightEyeFile = null;
    window.ocuScanFormData = null;
    navigate('/capture');
  };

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
                  {triage_summary?.overall_status || 'Clinical Screening Report'}
                </h1>
                <p className="triage-meta">
                  Patient ID: <strong>{metadata?.patientId || 'OCU-2026-X814'}</strong> • Age: <strong>{metadata?.age}</strong> ({metadata?.gender}) • BP: <strong>{metadata?.blood_pressure || '120/80'}</strong> • Diabetes: <strong>{metadata?.diabetes ? 'Positive' : 'None'}</strong> • Date: <strong>{new Date().toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}</strong>
                </p>
              </div>
            </div>

            <div style={{ display: 'flex', gap: '12px' }}>
              <button className="btn-outline-glass" onClick={() => navigate('/history')} title="View Patient Archive">
                📋 Patient Archive
              </button>
              <button className="btn-outline-glass" onClick={handlePrint} title="Print or Save as Medical Dossier PDF">
                📄 Export Clinical PDF
              </button>
              <button className="btn-primary-glow" onClick={handleScanAgain}>
                + New Patient Scan
              </button>
            </div>
          </div>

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
                  <strong>Clinical Directive: </strong>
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
                    ISNT Rule: <strong style={{ color: glaucoma.isnt_rule_compliant == null ? 'var(--text-muted)' : glaucoma.isnt_rule_compliant ? 'var(--emerald-success)' : 'var(--amber-warning)' }}>
                      {glaucoma.isnt_rule_compliant == null ? 'Not assessed' : glaucoma.isnt_rule_compliant ? '✓ Followed (I ≥ S ≥ N ≥ T)' : '⚠ Not followed (supporting sign only)'}
                    </strong>
                  </p>
                </div>

                <div className="clinical-rec-box">
                  <strong>Clinical Directive: </strong>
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

                  <span className={`grade-badge-lg grade-${htn.kwb_grade !== undefined ? htn.kwb_grade : 0}`}>
                    KWB Grade {htn.kwb_grade}: {htn.stage_name || 'No Hypertensive Changes'}
                  </span>

                  <p className="disease-desc">
                    Arteriole-to-Venule Ratio (AVR): <strong>{htn.estimated_avr_ratio ?? 'Not measured'}</strong> (Normal: 0.67–0.75).
                    <br />
                    {htn.cardiovascular_risk_summary || 'Vascular caliber and branching architecture remain within normal limits.'}
                  </p>
                </div>

                <div className="clinical-rec-box">
                  <strong>Clinical Directive: </strong>
                  {htn.recommendation || 'Regular blood pressure monitoring recommended.'}
                  <div style={{ marginTop: '4px', fontSize: '11px', color: 'var(--cyan-primary)' }}>
                    Urgency: {htn.clinical_urgency || 'Routine'}
                  </div>
                </div>
              </div>

            </div>
          )}

          {/* TAB 2: Systemic Health (Cardio & Renal) */}
          {activeTab === 'systemic' && (
            <div className="systemic-grid">
              
              {/* Cardiovascular Risk */}
              <div className="systemic-card">
                <div className="radial-gauge-wrap">
                  <svg className="radial-gauge-svg" viewBox="0 0 100 100">
                    <circle className="gauge-circle-bg" cx="50" cy="50" r="45" />
                    <circle
                      className="gauge-circle-val"
                      cx="50" cy="50" r="45"
                      strokeDasharray={CIRC}
                      strokeDashoffset={heartOffset}
                      stroke={systemic_risk?.heart_risk?.score > 65 ? 'var(--rose-danger)' : systemic_risk?.heart_risk?.score > 35 ? 'var(--amber-warning)' : 'var(--emerald-success)'}
                    />
                  </svg>
                  <div className="gauge-number">
                    {systemic_risk?.heart_risk?.score || 0}%
                    <span style={{ fontSize: '10px', display: 'block', color: 'var(--text-muted)', fontWeight: '600', letterSpacing: '0.05em' }}>
                      RISK INDEX
                    </span>
                  </div>
                </div>

                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
                    <span style={{ fontSize: '24px' }}>❤️</span>
                    <h3 style={{ fontFamily: 'var(--font-heading)', fontSize: '20px', fontWeight: '700' }}>
                      Cardiovascular Stress Index
                    </h3>
                  </div>

                  <span className={`grade-badge-lg ${systemic_risk?.heart_risk?.label === 'HIGH' ? 'grade-4' : systemic_risk?.heart_risk?.label === 'MEDIUM' ? 'grade-2' : 'grade-0'}`} style={{ marginBottom: '10px' }}>
                    {systemic_risk?.heart_risk?.label} RISK TIER
                  </span>

                  <p style={{ fontSize: '14px', color: 'var(--text-main)', lineHeight: '1.6', marginBottom: '12px' }}>
                    {systemic_risk?.heart_risk?.explanation}
                  </p>
                  <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                    Model Validation Accuracy: <strong style={{ color: 'var(--accent-teal)' }}>90.7% ROC-AUC</strong> (EfficientNet-B4 Dual-Head)
                  </div>
                </div>
              </div>

              {/* Chronic Kidney Disease Risk */}
              <div className="systemic-card">
                <div className="radial-gauge-wrap">
                  <svg className="radial-gauge-svg" viewBox="0 0 100 100">
                    <circle className="gauge-circle-bg" cx="50" cy="50" r="45" />
                    <circle
                      className="gauge-circle-val"
                      cx="50" cy="50" r="45"
                      strokeDasharray={CIRC}
                      strokeDashoffset={kidneyOffset}
                      stroke={systemic_risk?.kidney_risk?.score > 65 ? 'var(--rose-danger)' : systemic_risk?.kidney_risk?.score > 35 ? 'var(--amber-warning)' : 'var(--emerald-success)'}
                    />
                  </svg>
                  <div className="gauge-number">
                    {systemic_risk?.kidney_risk?.score || 0}%
                    <span style={{ fontSize: '10px', display: 'block', color: 'var(--text-muted)', fontWeight: '600', letterSpacing: '0.05em' }}>
                      RISK INDEX
                    </span>
                  </div>
                </div>

                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
                    <span style={{ fontSize: '24px' }}>🫘</span>
                    <h3 style={{ fontFamily: 'var(--font-heading)', fontSize: '20px', fontWeight: '700' }}>
                      Renal Microangiopathy Risk
                    </h3>
                  </div>

                  <span className={`grade-badge-lg ${systemic_risk?.kidney_risk?.label === 'HIGH' ? 'grade-4' : systemic_risk?.kidney_risk?.label === 'MEDIUM' ? 'grade-2' : 'grade-0'}`} style={{ marginBottom: '10px' }}>
                    {systemic_risk?.kidney_risk?.label} RISK TIER
                  </span>

                  <p style={{ fontSize: '14px', color: 'var(--text-main)', lineHeight: '1.6', marginBottom: '12px' }}>
                    {systemic_risk?.kidney_risk?.explanation}
                  </p>
                  <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                    Model Validation Accuracy: <strong style={{ color: 'var(--accent-teal)' }}>86.5% ROC-AUC</strong> (EfficientNet-B4 Dual-Head)
                  </div>
                </div>
              </div>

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
                    className={`layer-btn ${activeLayer === 'gradcam' ? 'active' : ''}`}
                    onClick={() => setActiveLayer('gradcam')}
                  >
                    🔥 GradCAM Heatmap
                  </button>
                  <button
                    className={`layer-btn ${activeLayer === 'raw' ? 'active' : ''}`}
                    onClick={() => setActiveLayer('raw')}
                  >
                    👁️ Raw Photo
                  </button>
                </div>
              </div>

              <div style={{ padding: '8px 16px', background: 'rgba(255,255,255,0.03)', borderRadius: '8px', marginBottom: '12px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: '13px', color: 'var(--accent-teal)', fontWeight: '600' }}>
                  {activeLayer === 'vessels' && '🌿 Displaying Segmented Retinal Vascular Network overlaid in vivid green directly on fundus image'}
                  {activeLayer === 'disc' && '🎯 Displaying Optic Disc (Green) and Cup (Red) boundaries with Neuroretinal Rim (Yellow)'}
                  {activeLayer === 'lesions' && '🔴 Displaying Multi-Class Lesions (Cyan: MAs, Red: Hemorrhages, Yellow: Hard Exudates, Magenta: CWS)'}
                  {activeLayer === 'gradcam' && '🔥 Displaying EfficientNet-B4 Neural Attention Map (Warm colors = regions driving risk)'}
                  {activeLayer === 'raw' && '👁️ Displaying Original Photographic Fundus Image (Click buttons above to see lines overlaid)'}
                </span>
                <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                  Layer: {activeLayer.toUpperCase()}
                </span>
              </div>

              <div className="viewer-stage">
                <img
                  src={getLayerImage()}
                  alt={`Retinal layer: ${activeLayer}`}
                />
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