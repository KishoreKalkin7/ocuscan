import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { getAnalysisStatus, startAnalysis } from '../services/api';
import {
  clearJob, eyesReady, isDemoScan, loadEyes, loadForm, loadJob, saveJob, saveResult,
} from '../services/scanSession';
import ClinicalNavbar from '../components/ClinicalNavbar';
import './Pages.css';

// Shown until the server's first status arrives; after that every step's
// status comes from the server (GET /analyses/{id}), not from a timer.
const INITIAL_STEPS = [
  'Image quality checks (both eyes)',
  'Left eye: vessels, optic disc, lesions, measurements',
  'Right eye: vessels, optic disc, lesions, measurements',
  'Risk-factor score and AI heatmaps',
  'Combining both eyes and saving the report',
].map((label) => ({ label, status: 'pending' }));

const POLL_MS = 600;
const MAX_POLL_FAILURES = 5;

/**
 * Turn an API failure into a message a clinician can act on.
 * Never substitute a result: a failed analysis must look like a failure.
 */
function describeError(error) {
  const status = error?.response?.status;
  const serverMessage = error?.response?.data?.error;
  if (status === 503) {
    return {
      title: 'Server busy',
      message: serverMessage || 'Too many scans are running.',
      hint: 'No result has been produced. Wait a moment and try again.',
    };
  }
  if (status === 404) {
    return {
      title: 'Analysis lost',
      message: 'The server no longer has this analysis (it may have restarted).',
      hint: 'No result has been produced. Try again.',
    };
  }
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

function buildFormData(eyes, form) {
  const formData = new FormData();
  formData.append('left_eye', eyes.left.file);
  formData.append('right_eye', eyes.right.file);
  formData.append('age', form.age);
  formData.append('gender', form.gender);
  formData.append('smoking', form.smoking);
  formData.append('alcohol', form.alcohol);
  formData.append('family_history', form.family_history);
  formData.append('diabetes', form.diabetes);
  formData.append('diabetes_type', form.diabetes ? (form.diabetes_type || 'unknown') : 'unknown');
  formData.append('is_demo', isDemoScan(eyes, form));
  if (form.patientId) formData.append('patient_id', form.patientId);
  if (form.height) formData.append('height', form.height);
  if (form.weight) formData.append('weight', form.weight);
  if (form.blood_pressure) formData.append('blood_pressure', form.blood_pressure);
  return formData;
}

function Analysing() {
  const navigate = useNavigate();
  const [steps, setSteps] = useState(INITIAL_STEPS);
  const [detail, setDetail] = useState(null);
  const [progress, setProgress] = useState(0);
  const [queuePosition, setQueuePosition] = useState(null);
  const [failure, setFailure] = useState(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    let pollTimer = null;
    let pollFailures = 0;
    setFailure(null);

    const fail = async (error) => {
      if (cancelled) return;
      await clearJob();
      console.error('Diagnostic pipeline failed:', error);
      setFailure(describeError(error));
    };

    const poll = async (jobId) => {
      if (cancelled) return;
      let st;
      try {
        st = await getAnalysisStatus(jobId);
        pollFailures = 0;
      } catch (error) {
        if (cancelled) return;
        // A 404 means the job is gone; brief network blips are retried.
        if (error?.response?.status === 404 || ++pollFailures >= MAX_POLL_FAILURES) {
          await fail(error);
        } else {
          pollTimer = setTimeout(() => poll(jobId), POLL_MS);
        }
        return;
      }
      if (cancelled) return;
      setSteps(st.steps);
      setDetail(st.detail);
      setProgress(st.progress);
      setQueuePosition(st.queue_position);
      if (st.status === 'done') {
        await saveResult(st.result);
        await clearJob();
        if (!cancelled) navigate('/results');
      } else if (st.status === 'failed') {
        await fail({ response: { status: st.error?.status || 500, data: { error: st.error?.message } } });
      } else {
        pollTimer = setTimeout(() => poll(jobId), POLL_MS);
      }
    };

    const run = async () => {
      const [eyes, form, job] = await Promise.all([loadEyes(), loadForm(), loadJob()]);
      if (cancelled) return;
      // Only images that passed the quality check, with a completed form,
      // can be analysed. Opening this page any other way goes back.
      if (!eyesReady(eyes) || !form) {
        navigate('/capture', { replace: true });
        return;
      }
      if (job?.id) {
        poll(job.id); // page was refreshed while the server was working
        return;
      }
      setSteps(INITIAL_STEPS);
      setProgress(0);
      try {
        const { job_id: jobId } = await startAnalysis(buildFormData(eyes, form));
        await saveJob({ id: jobId, started: Date.now() });
        poll(jobId);
      } catch (error) {
        await fail(error);
      }
    };

    // Deferred by one tick: React StrictMode mounts effects twice in
    // development, and the first (immediately cleaned-up) run must not send
    // a request, or every scan is analysed and saved twice.
    const start = setTimeout(run, 0);
    return () => {
      cancelled = true;
      clearTimeout(start);
      clearTimeout(pollTimer);
    };
  }, [navigate, attempt]);

  const retry = async () => {
    await clearJob();
    setAttempt((a) => a + 1);
  };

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
              <button type="button" className="btn-primary-glow" onClick={retry}>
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
          <p style={{ color: 'var(--text-muted)', fontSize: '15px', marginBottom: '16px' }} aria-live="polite">
            {queuePosition ? `Waiting for a free analysis slot (position ${queuePosition} in the queue)...`
              : detail || 'Running segmentation, lesion detection and grading...'}
          </p>
          <div
            role="progressbar"
            aria-label="Analysis progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(progress * 100)}
            style={{ height: '6px', background: 'var(--border-subtle)', borderRadius: '3px', margin: '0 auto 24px', maxWidth: '420px', overflow: 'hidden' }}
          >
            <div style={{ width: `${Math.round(progress * 100)}%`, height: '100%', background: 'var(--cyan-primary)', transition: 'width 0.4s' }} />
          </div>

          <div className="telemetry-card">
            {steps.map(({ label, status }) => (
              <div key={label} className="telemetry-item" data-status={status}>
                <div className={`telemetry-icon ${status}`}>
                  {status === 'done' ? '✓' : status === 'running' ? '⟳' : status === 'failed' ? '✗' : '○'}
                </div>
                <span style={{ color: status === 'done' ? 'var(--text-main)' : status === 'running' ? 'var(--cyan-primary)' : 'var(--text-dim)', fontWeight: status === 'running' ? '600' : '400' }}>
                  {label}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </>
  );
}

export default Analysing;
