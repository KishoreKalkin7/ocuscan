import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { getDiagnosticReports, getReportById, deleteReport, getClinicalStats } from '../services/api';
import ClinicalNavbar from '../components/ClinicalNavbar';
import { saveResult } from '../services/scanSession';
import './History.css';

function History() {
  const navigate = useNavigate();
  const [reports, setReports] = useState([]);
  const [stats, setStats] = useState({
    total_screenings: 0,
    high_priority_cases: 0,
    dr_positive_cases: 0,
    glaucoma_suspects: 0,
  });
  const [loading, setLoading] = useState(true);
  const [searchTerm, setSearchTerm] = useState('');
  const [filterTier, setFilterTier] = useState('ALL');
  const [actionLoadingId, setActionLoadingId] = useState(null);
  // Demo records (sample photos, demo profiles, seeded examples) are hidden
  // and never counted in the statistics unless asked for.
  const [showDemo, setShowDemo] = useState(false);
  const [loadError, setLoadError] = useState(null);

  useEffect(() => {
    loadData(searchTerm, showDemo);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [showDemo]);

  const loadData = async (query = '', includeDemo = showDemo) => {
    setLoading(true);
    setLoadError(null);
    try {
      const [reportsData, statsData] = await Promise.all([
        getDiagnosticReports(query, includeDemo),
        getClinicalStats(false),
      ]);
      setReports(reportsData.reports || []);
      setStats(statsData || {});
    } catch (err) {
      console.error('Failed to load clinical registry from database:', err);
      setLoadError('Could not load records: the OcuScan server is not reachable.');
    } finally {
      setLoading(false);
    }
  };

  const handleSearch = (e) => {
    e.preventDefault();
    loadData(searchTerm, showDemo);
  };

  const handleOpenDossier = async (reportId) => {
    setActionLoadingId(reportId);
    try {
      const fullReport = await getReportById(reportId);
      await saveResult(fullReport);
      navigate('/results');
    } catch (err) {
      console.error('Failed to fetch full report:', err);
      alert('Error loading clinical dossier. Please check server status.');
    } finally {
      setActionLoadingId(null);
    }
  };

  const handleDelete = async (e, reportId, patientId) => {
    e.stopPropagation();
    if (!window.confirm(`Delete the screening record for ${patientId}? This cannot be undone.`)) return;
    try {
      await deleteReport(reportId);
      setReports((prev) => prev.filter((r) => r.id !== reportId));
      const newStats = await getClinicalStats(false);
      setStats(newStats);
    } catch (err) {
      console.error('Delete failed:', err);
      alert('Could not delete record.');
    }
  };

  const filteredReports = reports.filter((r) => {
    if (filterTier === 'ALL') return true;
    if (filterTier === 'HIGH') return r.triage_badge === 'CRITICAL' || r.triage_badge === 'HIGH PRIORITY';
    if (filterTier === 'MODERATE') return r.triage_badge === 'MODERATE';
    if (filterTier === 'NORMAL') return r.triage_badge === 'NORMAL';
    return true;
  });

  const TIERS = [
    ['ALL', `All (${reports.length})`],
    ['HIGH', 'Urgent'],
    ['MODERATE', 'Refer or monitor'],
    ['NORMAL', 'Routine'],
  ];
  const badgeTone = (b) => (b === 'CRITICAL' || b === 'HIGH PRIORITY' ? 'refer' : b === 'MODERATE' ? 'monitor' : b === 'NORMAL' ? 'pass' : 'none');
  const badgeText = (b) => ({ CRITICAL: 'Urgent', 'HIGH PRIORITY': 'Prompt review', MODERATE: 'Refer or monitor', NORMAL: 'Routine' }[b] || 'Unknown');
  const glTone = (c) => (!c ? 'none' : c.startsWith('Glaucoma suspect') ? 'refer' : c.startsWith('Borderline') ? 'monitor' : c.startsWith('Not') ? 'none' : 'pass');

  return (
    <>
      <ClinicalNavbar />
      <main className="page records">
        <header className="records-head">
          <div className="page-head">
            <h1 className="page-title">Records</h1>
            <p className="page-lede">Screenings saved on this workstation.</p>
          </div>
          <button type="button" className="btn" onClick={() => navigate('/capture')}>Screen a patient</button>
        </header>

        <dl className="tally" aria-label="Totals for real scans">
          <div><dt>Screenings</dt><dd>{stats.total_screenings || 0}</dd></div>
          <div><dt>Urgent or prompt review</dt><dd>{stats.high_priority_cases || 0}</dd></div>
          <div><dt>Diabetic retinopathy found</dt><dd>{stats.dr_positive_cases || 0}</dd></div>
          <div><dt>Glaucoma suspects</dt><dd>{stats.glaucoma_suspects || 0}</dd></div>
        </dl>
        <p className="small muted tally-note">
          {stats.demo_records ? `Excludes ${stats.demo_records} demo record${stats.demo_records === 1 ? '' : 's'}.` : 'Real scans only (no demo records).'}
        </p>

        <div className="records-controls">
          <form onSubmit={handleSearch} className="search" role="search">
            <label htmlFor="records-search" className="sr-only">Search records</label>
            <input
              id="records-search"
              type="search"
              className="input"
              placeholder="Patient ID or finding"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
            />
            <button type="submit" className="btn btn-quiet">Search</button>
            {searchTerm && (
              <button type="button" className="btn-link" onClick={() => { setSearchTerm(''); loadData('', showDemo); }}>Clear</button>
            )}
          </form>
          <fieldset className="segmented segmented-sm" aria-label="Filter by result">
            {TIERS.map(([k, l]) => (
              <label key={k}>
                <input type="radio" name="tier" checked={filterTier === k} onChange={() => setFilterTier(k)} />
                <span>{l}</span>
              </label>
            ))}
          </fieldset>
          <label className="check">
            <input type="checkbox" checked={showDemo} onChange={(e) => setShowDemo(e.target.checked)} />
            Show demo records
          </label>
        </div>

        {loading ? (
          <p className="records-empty" role="status">Loading records</p>
        ) : loadError ? (
          <div className="records-empty" role="alert">
            <h2>{loadError}</h2>
            <p className="muted">Start the backend, then reload this page.</p>
          </div>
        ) : filteredReports.length === 0 ? (
          <div className="records-empty">
            <h2>No screening records found</h2>
            <p className="muted">Screen a patient to add the first record{showDemo ? '' : ', or show demo records'}.</p>
          </div>
        ) : (
          <div className="table-scroll">
            <table className="records-table">
              <thead>
                <tr>
                  <th scope="col">Patient</th>
                  <th scope="col">Screened</th>
                  <th scope="col">Result</th>
                  <th scope="col">Diabetic retinopathy</th>
                  <th scope="col">Glaucoma</th>
                  <th scope="col">Risk factors, heart and kidney</th>
                  <th scope="col"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody>
                {filteredReports.map((r) => (
                  <tr key={r.id} onClick={() => handleOpenDossier(r.id)} className="record-row">
                    <th scope="row">
                      <button type="button" className="record-open" onClick={(e) => { e.stopPropagation(); handleOpenDossier(r.id); }} disabled={actionLoadingId === r.id}>
                        {r.patient_id}
                      </button>
                      {r.is_demo && <span className="demo-tag" title="Demo record: not counted in the totals">Demo</span>}
                      <span className="muted small record-sub">{[r.age && `${r.age} years`, r.gender].filter(Boolean).join(', ')}</span>
                    </th>
                    <td className="small">{String(r.timestamp || '').replace('T', ' ').slice(0, 16)}</td>
                    <td><span className={`tone tone-${badgeTone(r.triage_badge)}`}>{badgeText(r.triage_badge)}</span></td>
                    <td className="small">{r.dr_grade == null ? 'Not gradable' : `Grade ${r.dr_grade}${r.dr_stage_name ? `, ${r.dr_stage_name}` : ''}`}</td>
                    <td className="small"><span className={`tone tone-${glTone(r.glaucoma_category)}`}>{r.glaucoma_category || 'Not assessed'}</span></td>
                    <td className="small">
                      {r.heart_risk_score != null ? Math.round(r.heart_risk_score) : 'n/a'}
                      {' and '}
                      {r.kidney_risk_score != null ? Math.round(r.kidney_risk_score) : 'n/a'}
                      <span className="muted"> of 100</span>
                    </td>
                    <td className="record-actions">
                      <button
                        type="button"
                        className="btn-link small"
                        onClick={(e) => handleDelete(e, r.id, r.patient_id)}
                        aria-label={`Delete record ${r.patient_id}`}
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </main>
    </>
  );
}

export default History;
