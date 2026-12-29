import React, { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { runPredictPipeline } from '../services/api';
import ClinicalNavbar from '../components/ClinicalNavbar';
import './Pages.css';

const STEPS = [
  'Image quality checks & contrast enhancement',
  'Segmenting retinal vessels',
  'Optic disc & cup detection (CDR & ISNT rule)',
  'Lesion detection (microaneurysms, haemorrhages, exudates)',
  'Vessel tortuosity & fractal dimension',
  'Risk model & clinical grading',
];

/**
 * Turn an API failure into a message a clinician can act on.
 * Never substitute a result: a failed analysis must look like a failure.
 */
function describeError(error) {
  const status = error?.response?.status;
  const serverMessage = error?.response?.data?.error;
  if (status === 422) {
    return {
      title: 'Image rejected',
      message: serverMessage || 'One of the images did not pass the quality checks.',
      hint: 'Go back and upload a clear, uncropped colour fundus photo for each eye.',
    };
  }
  if (status) {
    return {
      title: 'Analysis failed',
      message: serverMessage || `The server returned an error (HTTP ${status}).`,
      hint: 'No result has been produced. Try again, or contact support if it keeps failing.',
    };
  }
  if (error?.code === 'ECONNABORTED') {
    return {
      title: 'Analysis timed out',
      message: 'The server did not respond in time.',
      hint: 'No result has been produced. Try again.',
    };
  }
  return {
    title: 'Cannot reach the OcuScan server',
    message: error?.message || 'Network error.',
    hint: 'No result has been produced. Check that the backend is running, then try again.',
  };
}

function Analysing() {
  const navigate = useNavigate();
  const [stepIndex, setStepIndex] = useState(0);
  const [failure, setFailure] = useState(null);
  const [attempt, setAttempt] = useState(0);
  const timer = useRef(null);

  useEffect(() => {
    const form = window.ocuScanFormData;
    const left = window.leftEyeFile;
    const right = window.rightEyeFile;

    // Opening this page directly (or after a refresh) used to quietly run
    // the bundled DR sample images. Send the user back to choose images.
    if (!form || !left || !right) {
      navigate('/capture', { replace: true });
      return undefined;
    }

    let cancelled = false;
    setFailure(null);
    setStepIndex(0);

    // Progress indicator only: steps advance on a timer while the single
    // backend request runs; they are not individual server events.
    timer.current = setInterval(() => {
      setStepIndex((i) => Math.min(i + 1, STEPS.length - 1));
    }, 700);

    const formData = new FormData();
    formData.append('left_eye', left);
    formData.append('right_eye', right);
    formData.append('age', form.age);
    formData.append('gender', form.gender);
    formData.append('smoking', form.smoking);
    formData.append('alcohol', form.alcohol);
    formData.append('family_history', form.family_history);
    formData.append('diabetes', form.diabetes);
    formData.append('diabetes_type', form.diabetes ? (form.diabetes_type || 'unknown') : 'unknown');
    if (form.patientId) formData.append('patient_id', form.patientId);
    if (form.height) formData.append('height', form.height);
    if (form.weight) formData.append('weight', form.weight);
    if (form.blood_pressure) formData.append('blood_pressure', form.blood_pressure);

    // Deferred by one tick: React StrictMode mounts effects twice in
    // development, and the first (immediately cleaned-up) run must not send
    // a request, or every scan is analysed and saved twice.
    const start = setTimeout(() => runPredictPipeline(formData)
      .then((resultData) => {
        if (cancelled) return;
        clearInterval(timer.current);
        setStepIndex(STEPS.length);
        window.ocuScanResults = resultData;
        setTimeout(() => navigate('/results'), 400);
      })
      .catch((error) => {
        if (cancelled) return;
        clearInterval(timer.current);
        console.error('Diagnostic pipeline failed:', error);
        window.ocuScanResults = null;
        setFailure(describeError(error));
      }), 0);

    return () => {
      cancelled = true;
      clearTimeout(start);
      clearInterval(timer.current);
    };
  }, [navigate, attempt]);

  if (failure) {
    return (
      <>
        <ClinicalNavbar />
        <div className="screen">
          <div className="analysing-container" role="alert">
            <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '26px', fontWeight: '800', marginBottom: '8px', color: 'var(--rose-danger)' }}>
              {failure.title}
            </h2>
            <p style={{ color: 'var(--text-main)', fontSize: '15px', marginBottom: '8px' }}>{failure.message}</p>
            <p style={{ color: 'var(--text-muted)', fontSize: '14px', marginBottom: '28px' }}>{failure.hint}</p>
            <div style={{ display: 'flex', gap: '16px', justifyContent: 'center' }}>
              <button type="button" className="btn-outline-glass" onClick={() => navigate('/capture')}>
                Back to scans
              </button>
              <button type="button" className="btn-primary-glow" onClick={() => setAttempt((a) => a + 1)}>
                <span>Try again</span>
              </button>
            </div>
          </div>
        </div>
      </>
    );
  }

  return (
    <>
      <ClinicalNavbar />
      <div className="screen">
        <div className="analysing-container">
          <div className="retinal-radar">
            <div className="radar-beam"></div>
            <div className="radar-crosshair"></div>
            <div className="radar-crosshair vert"></div>
            <div className="radar-eye-icon">👁</div>
          </div>

          <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '26px', fontWeight: '800', marginBottom: '8px' }}>
            Retinal analysis in progress
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '15px', marginBottom: '32px' }}>
            Running segmentation, lesion detection and grading...
          </p>

          <div className="telemetry-card">
            {STEPS.map((text, index) => {
              const status = index < stepIndex ? 'done' : index === stepIndex ? 'running' : 'pending';
              return (
                <div key={text} className="telemetry-item">
                  <div className={`telemetry-icon ${status}`}>
                    {status === 'done' ? '✓' : status === 'running' ? '⟳' : '○'}
                  </div>
                  <span style={{ color: status === 'done' ? 'var(--text-main)' : status === 'running' ? 'var(--cyan-primary)' : 'var(--text-dim)', fontWeight: status === 'running' ? '600' : '400' }}>
                    {text}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </>
  );
}

export default Analysing;
