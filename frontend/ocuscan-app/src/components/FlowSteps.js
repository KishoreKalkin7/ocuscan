import React from 'react';
import { useNavigate } from 'react-router-dom';

const STEPS = [
  { key: 'photos', label: 'Photos', to: '/capture' },
  { key: 'patient', label: 'Patient', to: '/form' },
  { key: 'analysis', label: 'Analysis' },
  { key: 'report', label: 'Report' },
];

/** The four stages of a screening. Finished stages before the current one can be revisited. */
function FlowSteps({ current }) {
  const navigate = useNavigate();
  const idx = STEPS.findIndex((s) => s.key === current);
  return (
    <ol className="flow no-print" aria-label="Screening steps">
      {STEPS.map((s, i) => {
        const state = i < idx ? 'done' : i === idx ? 'current' : 'todo';
        const canGoBack = state === 'done' && s.to && current !== 'report' && current !== 'analysis';
        return (
          <li key={s.key} className="flow-step" data-state={state} aria-current={state === 'current' ? 'step' : undefined}>
            <span className="flow-label">
              {canGoBack ? <button type="button" onClick={() => navigate(s.to)}>{s.label}</button> : s.label}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

export default FlowSteps;
