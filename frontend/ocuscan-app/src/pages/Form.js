import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import ClinicalNavbar from '../components/ClinicalNavbar';
import { eyesReady, loadEyes, loadForm, saveForm } from '../services/scanSession';
import './Pages.css';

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
  preset: false,
});

const DEMO_PROFILES = {
  dr: {
    age: '62', gender: 'male', smoking: 'former', alcohol: 'occasional', family_history: true,
    diabetes: true, diabetes_type: 'type2', height: '172', weight: '86', blood_pressure: '148/92',
  },
  healthy: {
    age: '34', gender: 'female', smoking: 'never', alcohol: 'never', family_history: false,
    diabetes: false, diabetes_type: '', height: '165', weight: '58', blood_pressure: '118/76',
  },
};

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
  return errors;
}

function Form() {
  const navigate = useNavigate();
  const [formData, setFormData] = useState(emptyForm);
  const [errors, setErrors] = useState({});
  const [ready, setReady] = useState(false);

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
    <span role="alert" style={{ color: 'var(--rose-danger)', fontSize: '11px' }}>{errors[name]}</span>
  );

  if (!ready) return null;

  return (
    <>
      <ClinicalNavbar />
      <div className="screen">
        <div className="form-card">
          <div className="ehr-header">
            <div>
              <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '24px', fontWeight: '700' }}>
                Patient details
              </h2>
              <p style={{ color: 'var(--text-muted)', fontSize: '14px', marginTop: '4px' }}>
                Used for the risk-factor score and grading. Leave optional fields blank if not known; nothing is assumed.
              </p>
            </div>
            <div className="patient-id-tag">
              <label htmlFor="patientId">ID: </label>
              <input
                id="patientId"
                name="patientId"
                value={formData.patientId}
                onChange={handleChange}
                style={{ background: 'transparent', border: 'none', borderBottom: '1px solid var(--border-subtle)', color: 'inherit', fontWeight: 700, width: '140px' }}
              />
              {fieldError('patientId')}
            </div>
          </div>

          {/* Quick Preset Bar for Pitch */}
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px', background: 'rgba(255,255,255,0.03)', padding: '10px 16px', borderRadius: '12px' }}>
            <span style={{ fontSize: '13px', color: 'var(--text-muted)' }}>
              Demo profiles (saved as demo records):
            </span>
            <div style={{ display: 'flex', gap: '8px' }}>
              <button
                type="button"
                className="btn-demo-pill"
                onClick={() => handleFillPreset('dr')}
              >
                Demo A (hypertensive & diabetic)
              </button>
              <button
                type="button"
                className="btn-demo-pill"
                onClick={() => handleFillPreset('healthy')}
              >
                Demo B (healthy)
              </button>
              <button
                type="button"
                className="btn-demo-pill"
                onClick={handleClear}
              >
                Clear form
              </button>
            </div>
          </div>

          {formData.preset && (
            <p role="status" style={{ fontSize: '13px', color: 'var(--amber-warning)', margin: '-12px 0 20px' }}>
              Demo profile in use: this scan will be saved as a demo record and left out of the statistics.
            </p>
          )}

          <form onSubmit={handleSubmit} noValidate>
            {/* Section 1: Demographics */}
            <div style={{ marginBottom: '24px' }}>
              <h3 style={{ fontSize: '14px', color: 'var(--cyan-primary)', fontFamily: 'var(--font-mono)', textTransform: 'uppercase', marginBottom: '14px' }}>
                1. Patient Demographics
              </h3>
              <div className="form-grid-3">
                <div className="form-field">
                  <label className="field-label" htmlFor="age">Age (Years)</label>
                  <input
                    id="age"
                    type="number"
                    name="age"
                    className="field-input"
                    value={formData.age}
                    onChange={handleChange}
                    placeholder="e.g. 58"
                  />
                  {fieldError('age')}
                </div>

                <div className="form-field">
                  <label className="field-label" htmlFor="gender">Biological Sex</label>
                  <select
                    id="gender"
                    name="gender"
                    className="field-select"
                    value={formData.gender}
                    onChange={handleChange}
                  >
                    <option value="" disabled>Select...</option>
                    <option value="male">Male</option>
                    <option value="female">Female</option>
                    <option value="other">Other</option>
                  </select>
                  {fieldError('gender')}
                </div>

                <div className="form-field">
                  <label className="field-label" htmlFor="blood_pressure">Blood Pressure (Systolic/Diastolic, optional)</label>
                  <input
                    id="blood_pressure"
                    type="text"
                    name="blood_pressure"
                    className="field-input"
                    value={formData.blood_pressure}
                    onChange={handleChange}
                    placeholder="e.g. 142/88"
                  />
                  {fieldError('blood_pressure')}
                </div>
              </div>
            </div>

            {/* Section 2: Anthropometrics */}
            <div style={{ marginBottom: '24px' }}>
              <h3 style={{ fontSize: '14px', color: 'var(--cyan-primary)', fontFamily: 'var(--font-mono)', textTransform: 'uppercase', marginBottom: '14px' }}>
                2. Vitals & Anthropometrics
              </h3>
              <div className="form-grid-3">
                <div className="form-field">
                  <label className="field-label">Height (cm)</label>
                  <input
                    type="number"
                    name="height"
                    className="field-input"
                    value={formData.height}
                    onChange={handleChange}
                    placeholder="e.g. 174 (optional)"
                  />
                  {fieldError('height')}
                </div>

                <div className="form-field">
                  <label className="field-label">Weight (kg)</label>
                  <input
                    type="number"
                    name="weight"
                    className="field-input"
                    value={formData.weight}
                    onChange={handleChange}
                    placeholder="e.g. 84 (optional)"
                  />
                  {fieldError('weight')}
                </div>

                <div className="form-field">
                  <label className="field-label">Calculated BMI Index</label>
                  <div style={{ background: 'rgba(0,0,0,0.3)', border: '1px solid var(--border-subtle)', borderRadius: '10px', padding: '12px 14px', fontSize: '14px', color: 'var(--cyan-primary)', fontFamily: 'var(--font-mono)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span>{bmi ? `${bmi} kg/m²` : '--'}</span>
                    {bmi && (
                      <span style={{ fontSize: '11px', padding: '2px 8px', borderRadius: '10px', background: bmi > 25 ? 'rgba(245, 158, 11, 0.2)' : 'rgba(16, 185, 129, 0.2)', color: bmi > 25 ? 'var(--amber-warning)' : 'var(--emerald-success)' }}>
                        {bmi > 30 ? 'Obese' : bmi > 25 ? 'Overweight' : 'Normal'}
                      </span>
                    )}
                  </div>
                </div>
              </div>
            </div>

            {/* Section 3: Systemic Risk Factors */}
            <div style={{ marginBottom: '24px' }}>
              <h3 style={{ fontSize: '14px', color: 'var(--cyan-primary)', fontFamily: 'var(--font-mono)', textTransform: 'uppercase', marginBottom: '14px' }}>
                3. Systemic Medical History
              </h3>
              <div className="toggles-section">
                <div className="switch-box">
                  <div>
                    <div style={{ fontWeight: '600', fontSize: '14px' }}>Diagnosed Diabetes Mellitus</div>
                    <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Type 1 or Type 2 Diabetes</div>
                  </div>
                  <input
                    type="checkbox"
                    name="diabetes"
                    checked={formData.diabetes}
                    onChange={handleChange}
                    style={{ width: '20px', height: '20px', accentColor: 'var(--cyan-primary)', cursor: 'pointer' }}
                  />
                </div>

                <div className="switch-box">
                  <div>
                    <div style={{ fontWeight: '600', fontSize: '14px' }}>Family Cardiovascular History</div>
                    <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Early MI or stroke in first-degree relative</div>
                  </div>
                  <input
                    type="checkbox"
                    name="family_history"
                    checked={formData.family_history}
                    onChange={handleChange}
                    style={{ width: '20px', height: '20px', accentColor: 'var(--cyan-primary)', cursor: 'pointer' }}
                  />
                </div>
              </div>

              <div className="form-grid-3">
                {formData.diabetes && (
                  <div className="form-field">
                    <label className="field-label">Diabetes Type</label>
                    <select
                      id="diabetes_type"
                      name="diabetes_type"
                      className="field-select"
                      value={formData.diabetes_type}
                      onChange={handleChange}
                    >
                      <option value="" disabled>Select...</option>
                      <option value="type2">Type 2</option>
                      <option value="type1">Type 1</option>
                      <option value="unknown">Other / not known</option>
                    </select>
                    {fieldError('diabetes_type')}
                  </div>
                )}
                <div className="form-field">
                  <label className="field-label" htmlFor="smoking">Smoking Status</label>
                  <select
                    id="smoking"
                    name="smoking"
                    className="field-select"
                    value={formData.smoking}
                    onChange={handleChange}
                  >
                    <option value="" disabled>Select...</option>
                    <option value="never">Never Smoked</option>
                    <option value="former">Former Smoker</option>
                    <option value="current">Current Smoker</option>
                  </select>
                  {fieldError('smoking')}
                </div>

                <div className="form-field">
                  <label className="field-label" htmlFor="alcohol">Alcohol Intake</label>
                  <select
                    id="alcohol"
                    name="alcohol"
                    className="field-select"
                    value={formData.alcohol}
                    onChange={handleChange}
                  >
                    <option value="" disabled>Select...</option>
                    <option value="never">Never / Rare</option>
                    <option value="occasional">Moderate / Occasional</option>
                    <option value="frequent">Regular / Frequent</option>
                  </select>
                  {fieldError('alcohol')}
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', gap: '16px', justifyContent: 'flex-end', borderTop: '1px solid var(--border-subtle)', paddingTop: '24px' }}>
              <button
                type="button"
                className="btn-outline-glass"
                onClick={() => navigate('/capture')}
              >
                Back to Scans
              </button>
              <button
                type="submit"
                className="btn-primary-glow"
              >
                <span>Run analysis</span>
                <span>→</span>
              </button>
            </div>
          </form>
        </div>
      </div>
    </>
  );
}

export default Form;