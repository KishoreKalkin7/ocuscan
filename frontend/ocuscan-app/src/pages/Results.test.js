import { render, screen, fireEvent } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import Results from './Results';
import { saveResult } from '../services/scanSession';

jest.mock('../services/api', () => ({ getHealth: jest.fn(() => Promise.resolve({})) }));

const risk = (score, label, pct) => ({
  score, label, score_type: 'risk_factor_burden',
  explanation: 'This index counts recorded risk factors; it is not a 10-year risk and not an AI prediction.',
  factors: [{ factor: 'Diabetes', points: 14 }],
  missing_inputs: ['height/weight (BMI)'],
  model_output: { percent: pct, calibrated: false, inputs_used: ['left fundus photo', 'right fundus photo', 'age', 'sex (male)'], note: 'Raw output; uncalibrated.' },
});

beforeEach(async () => {
  await saveResult({
    triage_summary: { badge: 'MODERATE', overall_status: 'SPECIALIST REFERRAL RECOMMENDED' },
    systemic_risk: { heart_risk: risk(54, 'HIGH', 3.28), kidney_risk: risk(20, 'LOW', 26.29) },
    ophthalmic_diagnoses: { diabetic_retinopathy: {}, glaucoma: {}, hypertensive_retinopathy: {} },
    biomarkers: [], lesion_breakdown: {}, metadata: {},
    visual_layers: { raw_fundus: 'data:image/png;base64,AAA', gradcam_heart: 'data:image/png;base64,HL', gradcam_heart_right: 'data:image/png;base64,HR' },
  });
});

test('systemic cards show the rule-based index, its factors and the uncalibrated model output, with no AUC claim', async () => {
  render(<MemoryRouter><Results /></MemoryRouter>);
  await screen.findByText(/Systemic risk factors/i);
  expect(screen.getAllByText(/RISK-FACTOR BURDEN/).length).toBe(2);
  expect(screen.getAllByText('Diabetes: +14').length).toBe(2);
  expect(screen.getByText('3.28%')).toBeInTheDocument();
  expect(screen.getAllByText(/uncalibrated/).length).toBeGreaterThan(0);
  expect(screen.queryByText(/ROC-AUC/)).not.toBeInTheDocument();
  expect(screen.queryByText(/Accuracy/)).not.toBeInTheDocument();
});

test('the viewer switches layer and eye', async () => {
  render(<MemoryRouter><Results /></MemoryRouter>);
  await screen.findByText(/Research use only/);
  fireEvent.click(screen.getByRole('radio', { name: 'Heatmap, heart output' }));
  const stage = () => screen.getByRole('group', { name: /eye$/ });
  expect(stage().querySelector('.viewer-layer')).toHaveAttribute('src', 'data:image/png;base64,HR');
  fireEvent.click(screen.getByRole('radio', { name: 'Left eye OS' }));
  expect(stage().querySelector('.viewer-layer')).toHaveAttribute('src', 'data:image/png;base64,HL');
  fireEvent.click(screen.getByRole('radio', { name: 'Heatmap, kidney output' }));
  expect(screen.getByText(/not available/)).toBeInTheDocument();
});

test('the verdict is stated in plain words', async () => {
  render(<MemoryRouter><Results /></MemoryRouter>);
  expect(await screen.findByText('Refer to a specialist')).toBeInTheDocument();
});

test('the report states research use only', async () => {
  render(<MemoryRouter><Results /></MemoryRouter>);
  expect(await screen.findByText(/Research use only/)).toBeInTheDocument();
  expect(screen.getByText(/not a medical device/)).toBeInTheDocument();
});
