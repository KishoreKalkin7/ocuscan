import React from 'react';
import { useNavigate } from 'react-router-dom';
import ClinicalNavbar from '../components/ClinicalNavbar';
import './Pages.css';

function Landing() {
  const navigate = useNavigate();

  const handleLaunchPitchDemo = async () => {
    try {
      // Fetch sample retinal images and convert to File objects
      const leftResp = await fetch('/samples/sample_dr_left.png');
      const leftBlob = await leftResp.blob();
      const leftFile = new File([leftBlob], 'sample_dr_left.png', { type: 'image/png' });

      const rightResp = await fetch('/samples/sample_dr_right.png');
      const rightBlob = await rightResp.blob();
      const rightFile = new File([rightBlob], 'sample_dr_right.png', { type: 'image/png' });

      window.leftEyeFile = leftFile;
      window.rightEyeFile = rightFile;

      window.ocuScanFormData = {
        patientId: 'OCU-2026-8841',
        age: 58,
        gender: 'male',
        smoking: 'former',
        alcohol: 'occasional',
        family_history: true,
        diabetes: true,
        diabetes_type: 'type2',
        height: 174,
        weight: 84,
        blood_pressure: '142/88'
      };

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
            <span>●</span> FDA SaMD Class II Medical Protocol Architecture
          </div>

          <h1 className="hero-title">
            AI-Powered <span className="gradient-text">Dual-Eye Triage</span> & Multi-Organ Screening
          </h1>

          <p className="hero-subtitle">
            OcuScan non-invasively evaluates retinal microvasculature, optic nerve morphology, and vascular branching geometry to detect ophthalmic and systemic diseases in under 60 seconds.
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
              ⚡ Instant Pitch Demo Case
            </button>
          </div>

          {/* 5 Disease Modalities */}
          <div className="modality-grid">
            <div className="modality-card">
              <span className="modality-icon">🩸</span>
              <h3 className="modality-title">Diabetic Retinopathy</h3>
              <p className="modality-desc">
                ETDRS 5-stage classification with automated microaneurysm, hemorrhage & exudate counting.
              </p>
              <span className="modality-badge">ETDRS Grade 0–4</span>
            </div>

            <div className="modality-card">
              <span className="modality-icon">👁</span>
              <h3 className="modality-title">Glaucoma Suspect</h3>
              <p className="modality-desc">
                DeepLabV3+ optic disc & cup segmentation, Cup-to-Disc Ratio (CDR), and ISNT rule validation.
              </p>
              <span className="modality-badge">CDR & ISNT Rule</span>
            </div>

            <div className="modality-card">
              <span className="modality-icon">🩺</span>
              <h3 className="modality-title">Hypertensive Retinopathy</h3>
              <p className="modality-desc">
                Keith-Wagener-Barker classification evaluating true AVR, focal narrowing, and tortuosity.
              </p>
              <span className="modality-badge">KWB Grade I–IV</span>
            </div>

            <div className="modality-card">
              <span className="modality-icon">❤️</span>
              <h3 className="modality-title">Cardiovascular Risk</h3>
              <p className="modality-desc">
                EfficientNet-B4 multimodal fusion predicting 10-year systemic cardiovascular stress.
              </p>
              <span className="modality-badge">AUC 0.907</span>
            </div>

            <div className="modality-card">
              <span className="modality-icon">🫘</span>
              <h3 className="modality-title">Chronic Kidney Disease</h3>
              <p className="modality-desc">
                Retinal microangiopathy assessment correlating vascular rarefaction with renal function.
              </p>
              <span className="modality-badge">AUC 0.865</span>
            </div>
          </div>

          {/* Clinical Validation Badges */}
          <div style={{ display: 'flex', gap: '24px', justifyContent: 'center', color: 'var(--text-dim)', fontSize: '13px', borderTop: '1px solid var(--border-subtle)', paddingTop: '24px' }}>
            <span>✓ Bilateral Multimodal Fusion</span>
            <span>✓ Gradient-Weighted Class Activation Maps (GradCAM)</span>
            <span>✓ Minkowski-Bouligand Fractal Dimension ($D_f$)</span>
            <span>✓ HIPAA / DICOM Architecture Ready</span>
          </div>
        </div>
      </div>
    </>
  );
}

export default Landing;