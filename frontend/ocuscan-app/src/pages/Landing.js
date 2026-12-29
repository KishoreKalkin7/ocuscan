import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import ClinicalNavbar from '../components/ClinicalNavbar';
import { validateScanImage } from '../services/api';
import { clearScan, saveEye, saveForm } from '../services/scanSession';
import './Pages.css';

function Landing() {
  const navigate = useNavigate();
  const [demoError, setDemoError] = useState(null);

  // Demo: the bundled sample photos go through the same server-side quality
  // check as any upload, and the scan is saved as a demo record.
  const handleLaunchPitchDemo = async () => {
    setDemoError(null);
    try {
      await clearScan();
      for (const side of ['left', 'right']) {
        const resp = await fetch(`/samples/sample_dr_${side}.png`);
        const file = new File([await resp.blob()], `sample_dr_${side}.png`, { type: 'image/png' });
        const validation = await validateScanImage(file);
        if (!validation.valid) {
          setDemoError(validation.reason || 'The demo images could not be checked.');
          return;
        }
        await saveEye(side, { file, validation, source: 'sample' });
      }
      await saveForm({
        patientId: 'DEMO-0001',
        age: 58,
        gender: 'male',
        smoking: 'former',
        alcohol: 'occasional',
        family_history: true,
        diabetes: true,
        diabetes_type: 'type2',
        height: 174,
        weight: 84,
        blood_pressure: '142/88',
        preset: true,
      });
      navigate('/analysing');
    } catch (e) {
      navigate('/capture');
    }
  };

  return (
    <>
      <ClinicalNavbar onFastDemo={handleLaunchPitchDemo} />
      <div className="screen">
        <div className="landing-hero">
          <div className="hero-pill">
            <span>●</span> Research prototype · Not a medical device
          </div>

          <h1 className="hero-title">
            AI-Powered <span className="gradient-text">Dual-Eye Triage</span> & Multi-Organ Screening
          </h1>

          <p className="hero-subtitle">
            OcuScan analyses colour fundus photos of both eyes: retinal vessels, the optic disc and cup, and visible lesions, alongside a rule-based risk-factor score. It is a research tool for screening studies, not for diagnosis.
          </p>

          <div className="hero-actions">
            <button className="btn-primary-glow" onClick={() => navigate('/capture')}>
              <span>👁 Start Patient Triage</span>
              <span>→</span>
            </button>
            <button className="btn-outline-glass" onClick={() => navigate('/history')}>
              📋 Patient Archive
            </button>
            <button className="btn-outline-glass" onClick={handleLaunchPitchDemo}>
              ⚡ Run demo case
            </button>
          </div>
          {demoError && (
            <p role="alert" style={{ color: 'var(--rose-danger)', fontSize: '14px', marginTop: '-12px' }}>
              Demo could not start: {demoError}
            </p>
          )}

          {/* 5 Disease Modalities */}
          <div className="modality-grid">
            <div className="modality-card">
              <span className="modality-icon">🩸</span>
              <h3 className="modality-title">Diabetic Retinopathy</h3>
              <p className="modality-desc">
                International Clinical DR scale (ICDR), graded from automatically detected microaneurysms, haemorrhages and exudates.
              </p>
              <span className="modality-badge">ICDR grade 0–4</span>
            </div>

            <div className="modality-card">
              <span className="modality-icon">👁</span>
              <h3 className="modality-title">Glaucoma Suspect</h3>
              <p className="modality-desc">
                U-Net optic disc and cup segmentation (trained on PAPILA), vertical cup-to-disc ratio and ISNT rule check.
              </p>
              <span className="modality-badge">CDR & ISNT Rule</span>
            </div>

            <div className="modality-card">
              <span className="modality-icon">🩺</span>
              <h3 className="modality-title">Hypertensive Retinopathy</h3>
              <p className="modality-desc">
                Measured artery/vein calibre ratio and haemorrhage/exudate pattern. Covers only some Keith-Wagener-Barker signs.
              </p>
              <span className="modality-badge">Partial KWB signs</span>
            </div>

            <div className="modality-card">
              <span className="modality-icon">❤️</span>
              <h3 className="modality-title">Cardiovascular Risk</h3>
              <p className="modality-desc">
                Rule-based risk-factor burden, shown alongside a dual-eye EfficientNet-B4 research output (uncalibrated).
              </p>
              <span className="modality-badge">Risk-factor index</span>
            </div>

            <div className="modality-card">
              <span className="modality-icon">🫘</span>
              <h3 className="modality-title">Chronic Kidney Disease</h3>
              <p className="modality-desc">
                Rule-based kidney risk-factor burden, shown alongside the same network's research output (uncalibrated).
              </p>
              <span className="modality-badge">Risk-factor index</span>
            </div>
          </div>

          {/* Clinical Validation Badges */}
          <div style={{ display: 'flex', gap: '24px', justifyContent: 'center', color: 'var(--text-dim)', fontSize: '13px', borderTop: '1px solid var(--border-subtle)', paddingTop: '24px' }}>
            <span>Both eyes analysed</span>
            <span>GradCAM heatmaps</span>
            <span>PNG / JPEG fundus photos (DICOM not supported)</span>
            <span>Not validated for clinical use</span>
          </div>
        </div>
      </div>
    </>
  );
}

export default Landing;