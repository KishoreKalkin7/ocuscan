import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import ClinicalNavbar from '../components/ClinicalNavbar';
import Aperture from '../components/Aperture';
import FlowSteps from '../components/FlowSteps';
import { eyesReady, loadEyes, loadForm, saveForm } from '../services/scanSession';
import './Form.css';

const suggestPatientId = () => `OCU-${new Date().getFullYear()}-${Math.floor(1000 + Math.random() * 9000)}`;

// The form starts empty: no value is assumed for a patient.
const emptyForm = () => ({
  patientId: suggestPatientId(),
  age: '',
  gender: '',
  smoking: '',
  alcohol: '',
  family_history: false,
  diabetes: false,
  diabetes_type: '',
  height: '',
  weight: '',
  blood_pressure: '',
  cholesterol: '',
  hypertension_diagnosed: '',
  cvd_history: '',
  heart_failure: '',
  leg_circulation: '',
  anaemia: '',
  proteinuria: '',
  preset: false,
});

const DEMO_PROFILES = {
  dr: {
    age: '62', gender: 'male', smoking: 'former', alcohol: 'occasional', family_history: true,
    diabetes: true, diabetes_type: 'type2', height: '172', weight: '86', blood_pressure: '148/92',
    cholesterol: '228', hypertension_diagnosed: 'yes', cvd_history: 'no', heart_failure: 'no',
    leg_circulation: 'no', anaemia: 'no', proteinuria: 'not_known',
  },
  healthy: {
    age: '34', gender: 'female', smoking: 'never', alcohol: 'never', family_history: false,
    diabetes: false, diabetes_type: '', height: '165', weight: '58', blood_pressure: '118/76',
    cholesterol: '', hypertension_diagnosed: 'no', cvd_history: 'no', heart_failure: 'no',
    leg_circulation: 'no', anaemia: 'no', proteinuria: 'no',
  },
};

const YES_NO_UNKNOWN = [['yes', 'Yes'], ['no', 'No'], ['not_known', 'Not known']];
const HISTORY_QUESTIONS = [
  ['hypertension_diagnosed', 'High blood pressure diagnosed or treated'],
  ['cvd_history', 'Heart attack or stroke'],
  ['heart_failure', 'Heart failure'],
  ['leg_circulation', 'Circulation problems in the legs'],
  ['anaemia', 'Anaemia'],
  ['proteinuria', 'Protein in the urine'],
];

export function validateForm(f) {
  const errors = {};
  const age = Number(f.age);
  if (f.age === '' || !Number.isInteger(age) || age < 1 || age > 120) errors.age = 'Enter an age from 1 to 120';
  if (!f.gender) errors.gender = 'Select biological sex';
  if (!f.smoking) errors.smoking = 'Select smoking status';
  if (!f.alcohol) errors.alcohol = 'Select alcohol intake';
  if (f.diabetes && !f.diabetes_type) errors.diabetes_type = 'Select the diabetes type (or "not known")';
  if (!String(f.patientId || '').trim()) errors.patientId = 'Enter a patient ID';
  if (f.blood_pressure) {
    const m = String(f.blood_pressure).match(/^\s*(\d{2,3})\s*\/\s*(\d{2,3})\s*$/);
    const sys = m && Number(m[1]);
    const dia = m && Number(m[2]);
    if (!m || sys < 60 || sys > 260 || dia < 30 || dia > 160 || dia >= sys) {
      errors.blood_pressure = 'Use systolic/diastolic, e.g. 128/82';
    }
  }
  if (f.height !== '' && (Number(f.height) < 50 || Number(f.height) > 250)) errors.height = 'Height in cm (50-250)';
  if (f.weight !== '' && (Number(f.weight) < 2 || Number(f.weight) > 350)) errors.weight = 'Weight in kg (2-350)';
  if (f.cholesterol !== '' && f.cholesterol != null && (Number(f.cholesterol) < 50 || Number(f.cholesterol) > 500)) {
    errors.cholesterol = 'Total cholesterol in mg/dL (50-500)';
  }
  return errors;
}

function Form() {
  const navigate = useNavigate();
  const [formData, setFormData] = useState(emptyForm);
  const [errors, setErrors] = useState({});
  const [ready, setReady] = useState(false);
  const [thumbs, setThumbs] = useState({});

  // The form is only reachable with two images that passed the quality
  // check; a form filled in earlier for this scan is restored.
  useEffect(() => {
    let alive = true;
    Promise.all([loadEyes(), loadForm()]).then(([eyes, saved]) => {
      if (!alive) return;
      if (!eyesReady(eyes)) {
        navigate('/capture', { replace: true });
        return;
      }
      if (saved) setFormData({ ...emptyForm(), ...saved });
      try {
        setThumbs({ left: URL.createObjectURL(eyes.left.file), right: URL.createObjectURL(eyes.right.file) });
      } catch (e) {
        setThumbs({});
      }
      setReady(true);
    });
    return () => { alive = false; };
  }, [navigate]);

  const calculateBMI = () => {
    const h = parseFloat(formData.height) / 100;
    const w = parseFloat(formData.weight);
    if (h > 0 && w > 0) {
      const bmi = (w / (h * h)).toFixed(1);
      return bmi;
    }
    return null;
  };

  const bmi = calculateBMI();

  const handleChange = (e) => {
    const { name, value, type, checked } = e.target;
    setFormData((prev) => ({
      ...prev,
      [name]: type === 'checkbox' ? checked : value,
    }));
    setErrors((prev) => ({ ...prev, [name]: null }));
  };

  // Demo profiles are marked, so these scans are saved as demo records.
  const handleFillPreset = (type = 'dr') => {
    setFormData((prev) => ({ ...prev, ...DEMO_PROFILES[type], preset: true }));
    setErrors({});
  };

  const handleClear = () => {
    setFormData(emptyForm());
    setErrors({});
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    const newErrors = validateForm(formData);
    if (Object.keys(newErrors).length > 0) {
      setErrors(newErrors);
      return;
    }
    await saveForm({ ...formData, patientId: formData.patientId.trim() });
    navigate('/analysing');
  };

  const fieldError = (name) => errors[name] && (
    <span role="alert" className="field-error" id={`${name}-error`}>{errors[name]}</span>
  );

  const choice = (name, legend, options) => (
    <fieldset className="field" aria-invalid={Boolean(errors[name])} aria-describedby={errors[name] ? `${name}-error` : undefined}>
      <legend className="field-label">{legend}</legend>
      <div className="segmented" role="radiogroup" aria-label={legend}>
        {options.map(([value, label]) => (
          <label key={value}>
            <input type="radio" name={name} value={value} checked={formData[name] === value} onChange={handleChange} />
            <span>{label}</span>
          </label>
        ))}
      </div>
      {fieldError(name)}
    </fieldset>
  );

  const toggle = (name, label, hint) => (
    <label className="switch">
      <input type="checkbox" name={name} checked={formData[name]} onChange={handleChange} />
      <span className="switch-track" aria-hidden="true" />
      <span className="switch-text">
        <strong>{label}</strong>
        <span className="small muted">{hint}</span>
      </span>
    </label>
  );

  const bmiBand = bmi ? (bmi >= 30 ? 'obese range' : bmi >= 25 ? 'overweight range' : bmi < 18.5 ? 'underweight range' : 'healthy range') : null;

  if (!ready) return null;

  return (
    <>
      <ClinicalNavbar />
      <main className="page patient">
        <FlowSteps current="patient" />
        <div className="patient-grid">
          <aside className="patient-aside" aria-label="Photos for this screening">
            <div className="thumb-pair">
              <figure>
                <Aperture src={thumbs.right} alt="Right eye photo" state="passed" />
                <figcaption>Right eye <span className="eye-code">OD</span></figcaption>
              </figure>
              <figure>
                <Aperture src={thumbs.left} alt="Left eye photo" state="passed" />
                <figcaption>Left eye <span className="eye-code">OS</span></figcaption>
              </figure>
            </div>
            <button type="button" className="btn-link small" onClick={() => navigate('/capture')}>Change photos</button>
          </aside>

          <div>
            <header className="page-head">
              <h1 className="page-title">Patient</h1>
              <p className="page-lede">
                Used for the risk-factor score and for grading. Leave anything you do not know blank; nothing is assumed.
              </p>
            </header>

            <form onSubmit={handleSubmit} noValidate className="patient-form">
              {formData.preset && (
                <p role="status" className="demo-banner">
                  Demo profile in use. This scan will be saved as a demo record and left out of the statistics.
                  {' '}<button type="button" className="btn-link" onClick={handleClear}>Clear the form</button>
                </p>
              )}

              <section className="form-section" aria-labelledby="sec-patient">
                <h2 id="sec-patient" className="form-section-title">About the patient</h2>
                <div className="field-row">
                  <div className="field">
                    <label className="field-label" htmlFor="patientId">Patient ID</label>
                    <input id="patientId" name="patientId" className="input" value={formData.patientId} onChange={handleChange} autoComplete="off" />
                    {fieldError('patientId')}
                  </div>
                  <div className="field field-narrow">
                    <label className="field-label" htmlFor="age">Age (years)</label>
                    <input id="age" type="number" name="age" className="input" inputMode="numeric" value={formData.age} onChange={handleChange} min="1" max="120" />
                    {fieldError('age')}
                  </div>
                </div>
                {choice('gender', 'Biological sex', [['female', 'Female'], ['male', 'Male'], ['other', 'Other']])}
              </section>

              <section className="form-section" aria-labelledby="sec-health">
                <h2 id="sec-health" className="form-section-title">Health history</h2>
                {toggle('diabetes', 'Diagnosed with diabetes', 'Turns on diabetic retinopathy coding')}
                {formData.diabetes && choice('diabetes_type', 'Diabetes type', [['type2', 'Type 2'], ['type1', 'Type 1'], ['unknown', 'Not known']])}
                {toggle('family_history', 'Heart attack or stroke in a parent or sibling', 'Before age 55 in men or 65 in women')}
                {choice('smoking', 'Smoking', [['never', 'Never'], ['former', 'Former'], ['current', 'Current']])}
                {choice('alcohol', 'Alcohol', [['never', 'Never or rarely'], ['occasional', 'Occasional'], ['frequent', 'Regular']])}
              </section>

              <section className="form-section" aria-labelledby="sec-history">
                <h2 id="sec-history" className="form-section-title">Heart and kidney history</h2>
                <p className="small muted section-note">
                  These answers feed the kidney screen (SCORED). A previous heart attack or stroke means the
                  10-year heart risk model does not apply. Choose &ldquo;Not known&rdquo; rather than guessing.
                </p>
                {HISTORY_QUESTIONS.map(([name, label]) => (
                  <React.Fragment key={name}>{choice(name, label, YES_NO_UNKNOWN)}</React.Fragment>
                ))}
              </section>

              <section className="form-section" aria-labelledby="sec-measure">
                <h2 id="sec-measure" className="form-section-title">Measurements <span className="muted small">optional</span></h2>
                <div className="field-row">
                  <div className="field">
                    <label className="field-label" htmlFor="blood_pressure">Blood pressure (mmHg)</label>
                    <input id="blood_pressure" name="blood_pressure" className="input" value={formData.blood_pressure} onChange={handleChange} placeholder="128/82" inputMode="numeric" />
                    {fieldError('blood_pressure')}
                  </div>
                  <div className="field field-narrow">
                    <label className="field-label" htmlFor="height">Height (cm)</label>
                    <input id="height" type="number" name="height" className="input" value={formData.height} onChange={handleChange} />
                    {fieldError('height')}
                  </div>
                  <div className="field field-narrow">
                    <label className="field-label" htmlFor="weight">Weight (kg)</label>
                    <input id="weight" type="number" name="weight" className="input" value={formData.weight} onChange={handleChange} />
                    {fieldError('weight')}
                  </div>
                  <div className="field field-narrow">
                    <label className="field-label" htmlFor="cholesterol">Total cholesterol (mg/dL)</label>
                    <input id="cholesterol" type="number" name="cholesterol" className="input" value={formData.cholesterol} onChange={handleChange} />
                    {fieldError('cholesterol')}
                  </div>
                </div>
                <p className="small muted">
                  The heart risk needs blood pressure and either height and weight or total cholesterol.
                  With cholesterol it also accounts for diabetes.
                </p>
                <p className="bmi" aria-live="polite">
                  {bmi ? <>Body mass index <strong>{bmi}</strong> <span className="muted">({bmiBand})</span></> : <span className="muted">Body mass index appears when height and weight are filled in.</span>}
                </p>
              </section>

              <div className="form-actions">
                <button type="submit" className="btn">Run analysis</button>
                <p className="small muted">
                  Demo profiles:{' '}
                  <button type="button" className="btn-link" onClick={() => handleFillPreset('dr')}>Demo A (hypertensive and diabetic)</button>
                  {' or '}
                  <button type="button" className="btn-link" onClick={() => handleFillPreset('healthy')}>Demo B (healthy)</button>
                </p>
              </div>
            </form>
          </div>
        </div>
      </main>
    </>
  );
}

export default Form;
