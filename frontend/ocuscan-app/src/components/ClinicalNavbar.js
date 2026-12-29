import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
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

function ClinicalNavbar({ onFastDemo }) {
  const navigate = useNavigate();
  const server = useServerStatus();
  const label = {
    checking: 'Checking server...',
    online: 'Server online',
    offline: 'Server offline',
  }[server.state];

  return (
    <header className="clinical-navbar">
      <div className="nav-brand" onClick={() => navigate('/')}>
        <div className="brand-icon">👁</div>
        <div>
          <span className="brand-title">OCUSCAN</span>
          <span className="brand-tag">RESEARCH PROTOTYPE</span>
        </div>
      </div>

      <div className="nav-center-links">
        <button className="nav-link-btn" onClick={() => navigate('/')}>
          Overview
        </button>
        <button className="nav-link-btn" onClick={() => navigate('/history')}>
          📋 Patient Archive
        </button>
        <button className="nav-link-btn" onClick={() => navigate('/capture')}>
          + New Triage
        </button>
      </div>

      <div className="nav-status">
        <div className="status-indicator" title={server.health ? `Vessels: ${server.health.vessel_segmentation?.method || '?'}; optic disc: ${server.health.optic_disc_segmentation?.method || '?'}` : undefined}>
          <span className="pulse-dot" style={server.state === 'online' ? undefined : { background: 'var(--rose-danger)', animation: 'none' }}></span>
          <span>{label}</span>
        </div>
        {onFastDemo && (
          <button
            className="nav-btn-demo"
            onClick={onFastDemo}
            title="Run the sample demo case (saved as a demo record)"
          >
            ⚡ Demo case
          </button>
        )}
      </div>
    </header>
  );
}

export default ClinicalNavbar;
