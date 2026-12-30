import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { getAnalysisStatus, startAnalysis } from '../services/api';
import {
  clearJob, eyesReady, isDemoScan, loadEyes, loadForm, loadJob, saveJob, saveResult,
} from '../services/scanSession';
import ClinicalNavbar from '../components/ClinicalNavbar';
import Aperture from '../components/Aperture';
import FlowSteps from '../components/FlowSteps';
import './Analysing.css';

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
  if (form.cholesterol) formData.append('cholesterol', form.cholesterol);
  ['hypertension_diagnosed', 'cvd_history', 'heart_failure', 'leg_circulation', 'anaemia', 'proteinuria']
    .forEach((k) => { if (form[k] === 'yes' || form[k] === 'no') formData.append(k, form[k]); });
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
  const [currentStep, setCurrentStep] = useState(null);
  const [photos, setPhotos] = useState({});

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
      setCurrentStep(st.current_step || null);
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
      try {
        setPhotos({ left: URL.createObjectURL(eyes.left.file), right: URL.createObjectURL(eyes.right.file) });
      } catch (e) {
        setPhotos({});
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

  const eyeShown = currentStep === 'left' ? 'left' : currentStep === 'right' ? 'right' : null;
  const percent = Math.round(progress * 100);

  if (failure) {
    return (
      <>
        <ClinicalNavbar />
        <main className="page analysing">
          <FlowSteps current="analysis" />
          <section className="analysis-failure" role="alert">
            <h1 className="page-title">{failure.title}</h1>
            <p className="page-lede">{failure.message}</p>
            <p className="muted">{failure.hint}</p>
            <div className="failure-actions">
              <button type="button" className="btn" onClick={retry}>Try again</button>
              <button type="button" className="btn btn-quiet" onClick={() => navigate('/capture')}>Back to photos</button>
            </div>
          </section>
        </main>
      </>
    );
  }

  return (
    <>
      <ClinicalNavbar />
      <main className="page analysing">
        <FlowSteps current="analysis" />
        <div className="analysis-grid">
          <div className="scan-stage">
            <div className="scan-pair">
              {['right', 'left'].map((side) => (
                <figure key={side} className="scan-eye" data-active={eyeShown === side} data-done={steps.find((x) => x.label.toLowerCase().startsWith(side))?.status === 'done'}>
                  <Aperture src={photos[side]} alt={`${side === 'right' ? 'Right' : 'Left'} eye photo`} state={eyeShown === side ? 'checking' : 'idle'}>
                    <span />
                  </Aperture>
                  {eyeShown === side && <span className="scan-beam" aria-hidden="true" />}
                  <figcaption>{side === 'right' ? 'Right eye' : 'Left eye'} <span className="eye-code">{side === 'right' ? 'OD' : 'OS'}</span></figcaption>
                </figure>
              ))}
            </div>
          </div>

          <section className="analysis-steps" aria-labelledby="analysis-title">
            <h1 id="analysis-title" className="page-title">Analysing</h1>
            <p className="analysis-detail" aria-live="polite">
              {queuePosition ? `Waiting for a free analysis slot, position ${queuePosition} in the queue.`
                : detail || steps.find((x) => x.status === 'running')?.label || 'Starting the analysis.'}
            </p>
            <div
              className="meter"
              role="progressbar"
              aria-label="Analysis progress"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={percent}
            >
              <span style={{ width: `${percent}%` }} />
            </div>
            <ol className="step-list">
              {steps.map(({ label, status }) => (
                <li key={label} className="step" data-status={status}>
                  <span className="step-mark" aria-hidden="true" />
                  <span>{label}</span>
                  <span className="sr-only">
                    {status === 'done' ? ' (done)' : status === 'running' ? ' (in progress)' : status === 'failed' ? ' (failed)' : ''}
                  </span>
                </li>
              ))}
            </ol>
          </section>
        </div>
      </main>
    </>
  );
}

export default Analysing;
