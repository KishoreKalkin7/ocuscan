import { render, screen, fireEvent } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import Results from './Results';
import { saveResult } from '../services/scanSession';

jest.mock('../services/api', () => ({ getHealth: jest.fn(() => Promise.resolve({})) }));

const modelOutput = (pct) => ({ percent: pct, calibrated: false, inputs_used: ['left fundus photo', 'right fundus photo', 'age', 'sex (male)'], note: 'Raw output; uncalibrated.' });
const heart = {
  method: 'WHO 2019 cardiovascular risk model', method_reference: 'Kaptoge et al., Lancet Global Health 2019; recalibrated for South Asia',
  score: 23.4, percent: 23.4, label: 'HIGH', band: '20% to below 30%', score_type: 'who_cvd_10yr_percent',
  explanation: '23.4% chance of a heart attack or stroke in the next 10 years (20% to below 30%). High risk.',
  inputs_used: ['age', 'sex', 'systolic blood pressure', 'current smoking', 'BMI'], notes: [], model_output: modelOutput(3.28),
};
const kidney = {
  method: 'SCORED questionnaire', method_reference: 'Bang et al., Archives of Internal Medicine 2007',
  score: 5, max_score: 12, threshold: 4, positive: true, could_reach: 7, label: 'HIGH', score_type: 'scored_points',
  items: [
    { factor: 'Age 62 (60 to 69)', points: 3, possible: 3, answer: true },
    { factor: 'Female', points: 0, possible: 1, answer: false },
    { factor: 'Diabetes', points: 1, possible: 1, answer: true },
    { factor: 'High blood pressure', points: 1, possible: 1, answer: true },
    { factor: 'Protein in the urine', points: 0, possible: 1, answer: null },
  ],
  explanation: 'SCORED 5 of 12: about a 1 in 5 chance of chronic kidney disease.', notes: [], model_output: modelOutput(26.29),
};

beforeEach(async () => {
  await saveResult({
    triage_summary: { badge: 'MODERATE', overall_status: 'SPECIALIST REFERRAL RECOMMENDED' },
    systemic_risk: { heart_risk: heart, kidney_risk: kidney },
    ophthalmic_diagnoses: { diabetic_retinopathy: {}, glaucoma: {}, hypertensive_retinopathy: {} },
    biomarkers: [], lesion_breakdown: {}, metadata: {},
    visual_layers: { raw_fundus: 'data:image/png;base64,AAA', gradcam_heart: 'data:image/png;base64,HL', gradcam_heart_right: 'data:image/png;base64,HR' },
  });
});

test('heart shows the WHO 10-year risk and kidney the SCORED screen, with the network kept separate', async () => {
  render(<MemoryRouter><Results /></MemoryRouter>);
  await screen.findByText(/Heart and kidney risk/i);
  expect(screen.getByText('23.4')).toBeInTheDocument();
  expect(screen.getByText('20% to below 30%')).toBeInTheDocument();
  expect(screen.getByText(/Kaptoge et al/)).toBeInTheDocument();
  expect(screen.getByText('Screen positive')).toBeInTheDocument();
  expect(screen.getByText('+3')).toBeInTheDocument();
  expect(screen.getByText('not answered')).toBeInTheDocument();
  expect(screen.getByText('3.28%')).toBeInTheDocument();
  expect(screen.getAllByText(/uncalibrated/).length).toBe(2);
  expect(screen.getAllByText(/not used in this result/).length).toBe(2);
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

test('a validated retinal model is shown with its validation, and nothing when there is none', async () => {
  const { unmount } = render(<MemoryRouter><Results /></MemoryRouter>);
  await screen.findByText(/Heart and kidney risk/i);
  expect(screen.queryByText('From the photos')).not.toBeInTheDocument();
  unmount();
  await saveResult({
    triage_summary: { overall_status: 'ROUTINE ANNUAL SCREENING' },
    systemic_risk: {
      heart_risk: { ...heart, retinal_models: [{ target: 'acute_myocardial_infarction', label: 'previous heart attack', probability_percent: 11.2, dataset: 'mBRSET', n: 1291, positives: 98, auc: 0.71, auc_95ci: [0.65, 0.77], clinical_only_auc: 0.64, note: 'Not externally validated.' }] },
      kidney_risk: kidney,
    },
    ophthalmic_diagnoses: { diabetic_retinopathy: {}, glaucoma: {}, hypertensive_retinopathy: {} },
    biomarkers: [], lesion_breakdown: {}, metadata: {}, visual_layers: {},
  });
  render(<MemoryRouter><Results /></MemoryRouter>);
  expect(await screen.findByText('From the photos')).toBeInTheDocument();
  expect(screen.getByText(/Validated on mBRSET \(1291 patients/)).toBeInTheDocument();
});
