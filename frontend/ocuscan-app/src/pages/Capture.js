import React, { useEffect, useState, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { validateScanImage } from '../services/api';
import { loadEyes, saveEye } from '../services/scanSession';
import ClinicalNavbar from '../components/ClinicalNavbar';
import './Pages.css';

const ACCEPTED_TYPES = ['image/png', 'image/jpeg'];

function Capture() {
  const navigate = useNavigate();
  const [leftImage, setLeftImage] = useState(null);
  const [rightImage, setRightImage] = useState(null);
  const [leftStatus, setLeftStatus] = useState(null);
  const [rightStatus, setRightStatus] = useState(null);
  const [leftValidating, setLeftValidating] = useState(false);
  const [rightValidating, setRightValidating] = useState(false);

  const leftInputRef = useRef(null);
  const rightInputRef = useRef(null);
  // Latest selection per eye: a slow check for an earlier file must not
  // overwrite the result for the file now shown.
  const selection = useRef({ left: 0, right: 0 });

  const setters = {
    left: [setLeftImage, setLeftStatus, setLeftValidating],
    right: [setRightImage, setRightStatus, setRightValidating],
  };

  // Restore images chosen earlier in this scan (e.g. after a page refresh
  // or coming back from the patient form).
  useEffect(() => {
    let alive = true;
    loadEyes().then((eyes) => {
      if (!alive) return;
      ['left', 'right'].forEach((side) => {
        const entry = eyes[side];
        if (!entry?.file) return;
        const [setImage, setStatus] = setters[side];
        setImage({ url: URL.createObjectURL(entry.file), file: entry.file, source: entry.source });
        setStatus(entry.validation || null);
      });
    });
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleImageSelect = async (file, side, source = 'upload') => {
    if (!file) return;
    const [setImage, setStatus, setValidating] = setters[side];
    const token = ++selection.current[side];
    setImage({ url: URL.createObjectURL(file), file, source });

    let result;
    if (!ACCEPTED_TYPES.includes(file.type)) {
      result = { valid: false, reason: 'Only PNG or JPEG colour fundus photos are supported. DICOM and other formats are not.' };
    } else {
      setValidating(true);
      setStatus(null);
      result = await validateScanImage(file);
    }
    if (token !== selection.current[side]) return; // a newer image was chosen meanwhile
    setStatus(result);
    setValidating(false);
    await saveEye(side, { file, validation: result, source });
  };

  const handlePreloadSample = async (type = 'dr') => {
    try {
      const prefix = type === 'dr' ? 'sample_dr' : 'sample_normal';
      const leftResp = await fetch(`/samples/${prefix}_left.png`);
      const leftBlob = await leftResp.blob();
      const leftFile = new File([leftBlob], `${prefix}_left.png`, { type: 'image/png' });

      const rightResp = await fetch(`/samples/${prefix}_right.png`);
      const rightBlob = await rightResp.blob();
      const rightFile = new File([rightBlob], `${prefix}_right.png`, { type: 'image/png' });

      // Samples go through the same server-side check as any upload, and
      // are marked as demo images (kept out of the History statistics).
      await handleImageSelect(leftFile, 'left', 'sample');
      await handleImageSelect(rightFile, 'right', 'sample');
    } catch (e) {
      console.error('Error preloading samples:', e);
    }
  };

  // Both images must have passed the server-side quality check.
  const canProceed = Boolean(leftImage && rightImage && leftStatus?.valid && rightStatus?.valid
    && !leftValidating && !rightValidating);

  const handleContinue = () => {
    if (!canProceed) return;
    navigate('/form');
  };

  return (
    <>
      <ClinicalNavbar />
      <div className="screen">
        <div className="capture-container">
          <div className="section-header">
            <h2 className="section-title">Bilateral Fundus Scan Capture</h2>
            <p className="section-subtitle">
              Acquire non-mydriatic 45° macular and optic disc centered fundus scans for both eyes.
            </p>
          </div>

          {/* Quick Demo Preload Bar */}
          <div className="demo-shortcut-bar">
            <div className="demo-shortcut-title">
              Demo sample photos (marked as demo, not counted in statistics):
            </div>
            <div className="demo-shortcut-buttons">
              <button className="btn-demo-pill" onClick={() => handlePreloadSample('dr')}>
                Diabetic Retinopathy Case
              </button>
              <button className="btn-demo-pill" onClick={() => handlePreloadSample('normal')}>
                Healthy Control Case
              </button>
            </div>
          </div>

          {/* Dual Eye Workstation */}
          <div className="dual-capture-grid">
            {/* Left Eye (OS) */}
            <div className={`eye-panel ${leftStatus?.valid ? 'ready' : ''}`}>
              <div className="eye-header">
                <div>
                  <div className="eye-code">OS • Oculus Sinister</div>
                  <div className="eye-side-title">Left Retinal Field</div>
                </div>
                {leftStatus && (
                  <span className={`quality-badge ${leftStatus.valid ? 'valid' : 'invalid'}`}>
                    {leftStatus.valid ? '✓ Accepted' : '✗ Review'}
                  </span>
                )}
              </div>

              <input
                type="file"
                ref={leftInputRef}
                style={{ display: 'none' }}
                accept="image/png,image/jpeg"
                onChange={(e) => handleImageSelect(e.target.files[0], 'left')}
                aria-label="Left eye image"
              />

              <div
                className="dropzone-box"
                onClick={() => leftInputRef.current.click()}
              >
                {leftImage ? (
                  <img src={leftImage.url} alt="OS Left Fundus" className="preview-img" />
                ) : (
                  <div className="dropzone-content">
                    <div className="dropzone-icon">👁</div>
                    <div className="dropzone-label">
                      {leftValidating ? 'Evaluating scan quality...' : 'Select or Drop Left Eye (OS)'}
                    </div>
                    <div className="dropzone-hint">Colour fundus photo • PNG or JPEG only</div>
                  </div>
                )}
              </div>

              {leftValidating && (
                <p className="quality-card" style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Checking image quality...</p>
              )}
              {leftStatus && (
                <div className="quality-card">
                  <div className="quality-header">
                    <span>Quality Index</span>
                    <strong>{leftStatus.valid ? 'Passed' : leftStatus.unchecked ? 'Not checked' : 'Rejected'}</strong>
                  </div>
                  <p style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                    {leftStatus.reason}
                  </p>
                </div>
              )}
            </div>

            {/* Right Eye (OD) */}
            <div className={`eye-panel ${rightStatus?.valid ? 'ready' : ''}`}>
              <div className="eye-header">
                <div>
                  <div className="eye-code">OD • Oculus Dexter</div>
                  <div className="eye-side-title">Right Retinal Field</div>
                </div>
                {rightStatus && (
                  <span className={`quality-badge ${rightStatus.valid ? 'valid' : 'invalid'}`}>
                    {rightStatus.valid ? '✓ Accepted' : '✗ Review'}
                  </span>
                )}
              </div>

              <input
                type="file"
                ref={rightInputRef}
                style={{ display: 'none' }}
                accept="image/png,image/jpeg"
                onChange={(e) => handleImageSelect(e.target.files[0], 'right')}
                aria-label="Right eye image"
              />

              <div
                className="dropzone-box"
                onClick={() => rightInputRef.current.click()}
              >
                {rightImage ? (
                  <img src={rightImage.url} alt="OD Right Fundus" className="preview-img" />
                ) : (
                  <div className="dropzone-content">
                    <div className="dropzone-icon">👁</div>
                    <div className="dropzone-label">
                      {rightValidating ? 'Evaluating scan quality...' : 'Select or Drop Right Eye (OD)'}
                    </div>
                    <div className="dropzone-hint">Colour fundus photo • PNG or JPEG only</div>
                  </div>
                )}
              </div>

              {rightValidating && (
                <p className="quality-card" style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Checking image quality...</p>
              )}
              {rightStatus && (
                <div className="quality-card">
                  <div className="quality-header">
                    <span>Quality Index</span>
                    <strong>{rightStatus.valid ? 'Passed' : rightStatus.unchecked ? 'Not checked' : 'Rejected'}</strong>
                  </div>
                  <p style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                    {rightStatus.reason}
                  </p>
                </div>
              )}
            </div>
          </div>

          <div style={{ textAlign: 'center' }}>
            <button
              className="btn-primary-glow"
              disabled={!canProceed}
              onClick={handleContinue}
              style={{
                opacity: canProceed ? 1 : 0.4,
                cursor: canProceed ? 'pointer' : 'not-allowed',
                width: '320px',
                justifyContent: 'center'
              }}
            >
              <span>Proceed to Patient Vitals</span>
              <span>→</span>
            </button>
            {leftImage && rightImage && !canProceed && !leftValidating && !rightValidating && (
              <p style={{ marginTop: '12px', fontSize: '13px', color: 'var(--amber-warning)' }}>
                Both images must pass the quality check before analysis.
              </p>
            )}
          </div>
        </div>
      </div>
    </>
  );
}

export default Capture;