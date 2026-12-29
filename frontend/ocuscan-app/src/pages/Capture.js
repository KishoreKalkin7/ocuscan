import React, { useEffect, useState, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { validateScanImage } from '../services/api';
import { loadEyes, saveEye } from '../services/scanSession';
import ClinicalNavbar from '../components/ClinicalNavbar';
import Aperture from '../components/Aperture';
import FlowSteps from '../components/FlowSteps';
import './Capture.css';

const ACCEPTED_TYPES = ['image/png', 'image/jpeg'];

function Capture() {
  const navigate = useNavigate();
  const [leftImage, setLeftImage] = useState(null);
  const [rightImage, setRightImage] = useState(null);
  const [leftStatus, setLeftStatus] = useState(null);
  const [rightStatus, setRightStatus] = useState(null);
  const [leftValidating, setLeftValidating] = useState(false);
  const [rightValidating, setRightValidating] = useState(false);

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

  const eyes = [
    // Clinical convention: the right eye (OD) is shown on the left.
    { side: 'right', code: 'OD', name: 'Right eye', image: rightImage, status: rightStatus, validating: rightValidating },
    { side: 'left', code: 'OS', name: 'Left eye', image: leftImage, status: leftStatus, validating: leftValidating },
  ];

  const ringState = (eye) => {
    if (eye.validating) return 'checking';
    if (!eye.status) return 'idle';
    return eye.status.valid ? 'passed' : 'rejected';
  };

  const waitingFor = eyes.filter((e) => !e.image).map((e) => e.name.toLowerCase());

  return (
    <>
      <ClinicalNavbar />
      <main className="page capture">
        <FlowSteps current="photos" />
        <header className="page-head">
          <h1 className="page-title">Photos</h1>
          <p className="page-lede">
            One colour fundus photo of each eye, PNG or JPEG. Drop a file on a circle or click to choose one.
            Each photo is checked for focus, exposure and field of view before it is accepted.
          </p>
        </header>

        <div className="eye-pair">
          {eyes.map((eye) => {
            const state = ringState(eye);
            return (
              <section key={eye.side} className="eye" aria-labelledby={`eye-${eye.side}`}>
                <h2 id={`eye-${eye.side}`} className="eye-title">
                  {eye.name} <span className="eye-code">{eye.code}</span>
                </h2>
                <Aperture
                  src={eye.image?.url}
                  alt={`${eye.name} fundus photo`}
                  state={state}
                  accept="image/png,image/jpeg"
                  label={`${eye.name} image`}
                  onFile={(file) => handleImageSelect(file, eye.side)}
                >
                  <span className="drop-hint">
                    <strong>Drop the {eye.name.toLowerCase()} photo</strong>
                    <span>or click to choose a file</span>
                  </span>
                </Aperture>
                <div className="eye-status" aria-live="polite">
                  {state === 'checking' && <p className="tone tone-none">Checking image quality</p>}
                  {state === 'passed' && (
                    <>
                      <p className="tone tone-pass">Passed the quality check</p>
                      {eye.image?.source === 'sample' && <p className="small muted">Demo sample photo</p>}
                    </>
                  )}
                  {state === 'rejected' && (
                    <>
                      <p className="tone tone-refer">{eye.status.unchecked ? 'Not checked' : 'Not accepted'}</p>
                      <p className="small">{eye.status.reason}</p>
                    </>
                  )}
                  {state === 'idle' && <p className="small muted">No photo yet</p>}
                </div>
              </section>
            );
          })}
        </div>

        <div className="capture-actions">
          <div>
            <button type="button" className="btn" disabled={!canProceed} onClick={handleContinue}>
              Continue to patient details
            </button>
            {!canProceed && !leftValidating && !rightValidating && (
              <p className="small muted capture-why">
                {waitingFor.length
                  ? `Add the ${waitingFor.join(' and ')} photo to continue.`
                  : 'Both photos must pass the quality check to continue.'}
              </p>
            )}
          </div>
          <p className="small demo-samples">
            No photos to hand? Use demo samples:{' '}
            <button type="button" className="btn-link" onClick={() => handlePreloadSample('dr')}>diabetic retinopathy</button>
            {' or '}
            <button type="button" className="btn-link" onClick={() => handlePreloadSample('normal')}>healthy</button>.
            Demo scans are not counted in the records.
          </p>
        </div>
      </main>
    </>
  );
}

export default Capture;
