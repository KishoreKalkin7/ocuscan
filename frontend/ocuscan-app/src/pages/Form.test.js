import { render, screen, fireEvent, act } from '@testing-library/react';
import { MemoryRouter, Routes, Route } from 'react-router-dom';
import Form, { validateForm } from './Form';
import { clearScan, loadForm, saveEye } from '../services/scanSession';

jest.mock('../services/api', () => ({ getHealth: jest.fn(() => Promise.resolve({})) }));

function renderAt() {
  return render(
    <MemoryRouter initialEntries={['/form']}>
      <Routes>
        <Route path="/form" element={<Form />} />
        <Route path="/capture" element={<div>CAPTURE PAGE</div>} />
        <Route path="/analysing" element={<div>ANALYSING PAGE</div>} />
      </Routes>
    </MemoryRouter>
  );
}

const ok = { valid: true };

beforeEach(async () => {
  await clearScan();
  await saveEye('left', { file: new File(['x'], 'l.png'), validation: ok, source: 'upload' });
  await saveEye('right', { file: new File(['x'], 'r.png'), validation: ok, source: 'upload' });
});

test('the form starts empty: no diabetic profile is assumed', async () => {
  renderAt();
  expect(await screen.findByLabelText(/Age/)).toHaveValue(null);
  expect(screen.getByLabelText(/Blood pressure/)).toHaveValue('');
  // No sex, smoking or alcohol answer is pre-selected, and no switch is on
  expect(screen.getAllByRole('radio').every((r) => !r.checked)).toBe(true);
  expect(screen.getByRole('radiogroup', { name: 'Protein in the urine' })).toBeInTheDocument();
  expect(screen.getByLabelText(/Total cholesterol/)).toHaveValue(null);
  expect(screen.getAllByRole('checkbox').every((c) => !c.checked)).toBe(true);
  expect(screen.queryByRole('radiogroup', { name: 'Diabetes type' })).not.toBeInTheDocument();
});

test('choosing diabetes asks for its type', async () => {
  renderAt();
  fireEvent.click(await screen.findByRole('checkbox', { name: /Diagnosed with diabetes/ }));
  expect(screen.getByRole('radiogroup', { name: 'Diabetes type' })).toBeInTheDocument();
  fireEvent.click(screen.getByRole('radio', { name: 'Type 1' }));
  expect(screen.getByRole('radio', { name: 'Type 1' })).toBeChecked();
});

test('submitting an empty form shows what is missing', async () => {
  renderAt();
  fireEvent.click(await screen.findByText('Run analysis'));
  expect(await screen.findByText(/Enter an age/)).toBeInTheDocument();
  expect(screen.getByText(/Select biological sex/)).toBeInTheDocument();
  expect(screen.getByText(/Select smoking status/)).toBeInTheDocument();
  expect(screen.queryByText('ANALYSING PAGE')).not.toBeInTheDocument();
});

test('a demo profile is marked so the scan is saved as a demo record', async () => {
  renderAt();
  fireEvent.click(await screen.findByText(/Demo A/));
  expect(screen.getByText(/saved as a demo record and left out/)).toBeInTheDocument();
  await act(async () => { fireEvent.click(screen.getByText('Run analysis')); });
  expect(await screen.findByText('ANALYSING PAGE')).toBeInTheDocument();
  expect((await loadForm()).preset).toBe(true);
});

test('the form cannot be reached without two checked images', async () => {
  await saveEye('right', { file: new File(['x'], 'r.png'), validation: { valid: false, unchecked: true }, source: 'upload' });
  renderAt();
  expect(await screen.findByText('CAPTURE PAGE')).toBeInTheDocument();
});

test('blood pressure and body measurements are checked', () => {
  const base = { patientId: 'P1', age: '50', gender: 'male', smoking: 'never', alcohol: 'never', height: '', weight: '' };
  expect(validateForm({ ...base, blood_pressure: '' })).toEqual({});
  expect(validateForm({ ...base, blood_pressure: '128/82' })).toEqual({});
  expect(validateForm({ ...base, blood_pressure: '82/128' }).blood_pressure).toBeTruthy();
  expect(validateForm({ ...base, blood_pressure: 'high' }).blood_pressure).toBeTruthy();
  expect(validateForm({ ...base, height: '1.7' }).height).toBeTruthy();
  expect(validateForm({ ...base, diabetes: true, diabetes_type: '' }).diabetes_type).toBeTruthy();
});

test('cholesterol is checked as mg/dL', () => {
  const base = { patientId: 'P1', age: '50', gender: 'male', smoking: 'never', alcohol: 'never', height: '', weight: '' };
  expect(validateForm({ ...base, cholesterol: '' })).toEqual({});
  expect(validateForm({ ...base, cholesterol: '210' })).toEqual({});
  expect(validateForm({ ...base, cholesterol: '5.4' }).cholesterol).toBeTruthy();
});
