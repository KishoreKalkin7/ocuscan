import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import ClinicalNavbar from '../components/ClinicalNavbar';
import './Pages.css';

function Form() {
  const navigate = useNavigate();
  const [formData, setFormData] = useState({
    patientId: `OCU-2026-${Math.floor(1000 + Math.random() * 9000)}`,
    age: '58',
    gender: 'male',
    smoking: 'former',
    alcohol: 'occasional',
    family_history: true,
    diabetes: true,
    diabetes_type: 'type2',
    height: '174',
    weight: '84',
    blood_pressure: '142/88',
  });
  const [errors, setErrors] = useState({});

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

  const handleFillPreset = (type = 'dr') => {
    if (type === 'dr') {
      setFormData({
        patientId: `OCU-2026-${Math.floor(1000 + Math.random() * 9000)}`,
        age: '62',
        gender: 'male',
        smoking: 'former',
        alcohol: 'occasional',
        family_history: true,
        diabetes: true,
        diabetes_type: 'type2',
        height: '172',
        weight: '86',
        blood_pressure: '148/92',
      });
    } else {
      setFormData({
        patientId: `OCU-2026-${Math.floor(1000 + Math.random() * 9000)}`,
        age: '34',
        gender: 'female',
        smoking: 'never',
        alcohol: 'never',
        family_history: false,
        diabetes: false,
        diabetes_type: 'unknown',
        height: '165',
        weight: '58',
        blood_pressure: '118/76',
      });
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    const newErrors = {};
    if (!formData.age || formData.age < 1 || formData.age > 120) {
      newErrors.age = 'Valid age required';
    }
    if (!formData.gender) {
      newErrors.gender = 'Gender required';
    }

    if (Object.keys(newErrors).length > 0) {
      setErrors(newErrors);
      return;
    }

    window.ocuScanFormData = formData;
    navigate('/analysing');
  };

  return (
    <>
      <ClinicalNavbar />
      <div className="screen">
        <div className="form-card">
          <div className="ehr-header">
            <div>
              <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '24px', fontWeight: '700' }}>
                Electronic Health Record (EHR) & Vitals
              </h2>
              <p style={{ color: 'var(--text-muted)', fontSize: '14px', marginTop: '4px' }}>
                Multimodal clinical variables are fused with retinal embeddings.
              </p>
            </div>
            <div className="patient-id-tag">
              ID: <strong>{formData.patientId}</strong>
            </div>
          </div>

          {/* Quick Preset Bar for Pitch */}
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px', background: 'rgba(255,255,255,0.03)', padding: '10px 16px', borderRadius: '12px' }}>
            <span style={{ fontSize: '13px', color: 'var(--text-muted)' }}>
              ⚡ Quick Fill Clinical Profiles:
            </span>
            <div style={{ display: 'flex', gap: '8px' }}>
              <button
                type="button"
                className="btn-demo-pill"
                onClick={() => handleFillPreset('dr')}
              >
                Profile A (Hypertensive & Diabetic)
              </button>
              <button
                type="button"
                className="btn-demo-pill"
                onClick={() => handleFillPreset('healthy')}
              >
                Profile B (Healthy Baseline)
              </button>
            </div>
          </div>

          <form onSubmit={handleSubmit}>
            {/* Section 1: Demographics */}
            <div style={{ marginBottom: '24px' }}>
              <h3 style={{ fontSize: '14px', color: 'var(--cyan-primary)', fontFamily: 'var(--font-mono)', textTransform: 'uppercase', marginBottom: '14px' }}>
                1. Patient Demographics
              </h3>
              <div className="form-grid-3">
                <div className="form-field">
                  <label className="field-label">Age (Years)</label>
                  <input
                    type="number"
                    name="age"
                    className="field-input"
                    value={formData.age}
                    onChange={handleChange}
                    placeholder="e.g. 58"
                  />
                  {errors.age && <span style={{ color: 'var(--rose-danger)', fontSize: '11px' }}>{errors.age}</span>}
                </div>

                <div className="form-field">
                  <label className="field-label">Biological Sex</label>
                  <select
                    name="gender"
                    className="field-select"
                    value={formData.gender}
                    onChange={handleChange}
                  >
                    <option value="male">Male</option>
                    <option value="female">Female</option>
                    <option value="other">Other</option>
                  </select>
                </div>

                <div className="form-field">
                  <label className="field-label">Blood Pressure (Systolic/Diastolic)</label>
                  <input
                    type="text"
                    name="blood_pressure"
                    className="field-input"
                    value={formData.blood_pressure}
                    onChange={handleChange}
                    placeholder="e.g. 142/88"
                  />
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
                    placeholder="e.g. 174"
                  />
                </div>

                <div className="form-field">
                  <label className="field-label">Weight (kg)</label>
                  <input
                    type="number"
                    name="weight"
                    className="field-input"
                    value={formData.weight}
                    onChange={handleChange}
                    placeholder="e.g. 84"
                  />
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
                      name="diabetes_type"
                      className="field-select"
                      value={formData.diabetes_type}
                      onChange={handleChange}
                    >
                      <option value="type2">Type 2</option>
                      <option value="type1">Type 1</option>
                      <option value="unknown">Other / not known</option>
                    </select>
                  </div>
                )}
                <div className="form-field">
                  <label className="field-label">Smoking Status</label>
                  <select
                    name="smoking"
                    className="field-select"
                    value={formData.smoking}
                    onChange={handleChange}
                  >
                    <option value="never">Never Smoked</option>
                    <option value="former">Former Smoker</option>
                    <option value="current">Current Smoker</option>
                  </select>
                </div>

                <div className="form-field">
                  <label className="field-label">Alcohol Intake</label>
                  <select
                    name="alcohol"
                    className="field-select"
                    value={formData.alcohol}
                    onChange={handleChange}
                  >
                    <option value="never">Never / Rare</option>
                    <option value="occasional">Moderate / Occasional</option>
                    <option value="frequent">Regular / Frequent</option>
                  </select>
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
                <span>Execute Clinical AI Pipeline</span>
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