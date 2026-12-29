import React, { useEffect, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { getHealth } from '../services/api';

/** Server status from GET /health, not a hard-coded "Active". */
export function useServerStatus() {
  const [status, setStatus] = useState({ state: 'checking' });
  useEffect(() => {
    let alive = true;
    Promise.resolve()
      .then(() => getHealth())
      .then((h) => alive && setStatus(h?.status === 'healthy' ? { state: 'online', health: h } : { state: 'offline' }))
      .catch(() => alive && setStatus({ state: 'offline' }));
    return () => { alive = false; };
  }, []);
  return status;
}

/** A tiny fundus: black field, optic disc and two vessel arcs. */
export function FundusMark({ className = 'wordmark-mark' }) {
  return (
    <svg className={className} viewBox="0 0 32 32" aria-hidden="true">
      <circle cx="16" cy="16" r="15" fill="#000" />
      <circle cx="16" cy="16" r="13" fill="#c4452a" />
      <path d="M10 15c4-6 11-7 18-4M10 17c4 6 11 7 18 4" stroke="#7d1d10" strokeWidth="1.4" fill="none" />
      <circle cx="10" cy="16" r="3.4" fill="#f3c169" />
      <circle cx="20.5" cy="16" r="1.6" fill="#8e2412" />
    </svg>
  );
}

const LINKS = [
  { to: '/capture', label: 'Screen a patient', match: ['/capture', '/form', '/analysing', '/results'] },
  { to: '/history', label: 'Records', match: ['/history'] },
];

function ClinicalNavbar({ onFastDemo }) {
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const server = useServerStatus();
  const label = { checking: 'Checking server', online: 'Server online', offline: 'Server offline' }[server.state];
  const engines = server.health
    ? `Vessels: ${server.health.vessel_segmentation?.method || 'unknown'}. Optic disc: ${server.health.optic_disc_segmentation?.method || 'unknown'}.`
    : undefined;

  return (
    <header className="nav">
      <nav className="nav-inner" aria-label="Main">
        <button type="button" className="wordmark" onClick={() => navigate('/')} aria-label="OcuScan home">
          <FundusMark />
          <span className="wordmark-text">OCUSCAN</span>
        </button>
        <div className="nav-links">
          {LINKS.map((l) => (
            <button
              key={l.to}
              type="button"
              className="nav-link"
              aria-current={l.match.includes(pathname) ? 'page' : undefined}
              onClick={() => navigate(l.to)}
            >
              {l.label}
            </button>
          ))}
        </div>
        <div className="nav-end">
          {onFastDemo && (
            <button type="button" className="btn-link nav-demo" onClick={onFastDemo}>
              Run the demo case
            </button>
          )}
          <span className="server-state" data-state={server.state} title={engines} role="status">
            <span>{label}</span>
          </span>
        </div>
      </nav>
    </header>
  );
}

export default ClinicalNavbar;
