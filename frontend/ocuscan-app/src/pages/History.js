import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { getDiagnosticReports, getReportById, deleteReport, getClinicalStats } from '../services/api';
import ClinicalNavbar from '../components/ClinicalNavbar';
import './Pages.css';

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

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async (query = '') => {
    setLoading(true);
    try {
      const [reportsData, statsData] = await Promise.all([
        getDiagnosticReports(query),
        getClinicalStats(),
      ]);
      setReports(reportsData.reports || []);
      setStats(statsData || {});
    } catch (err) {
      console.error('Failed to load clinical registry from database:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleSearch = (e) => {
    e.preventDefault();
    loadData(searchTerm);
  };

  const handleOpenDossier = async (reportId) => {
    setActionLoadingId(reportId);
    try {
      const fullReport = await getReportById(reportId);
      window.ocuScanResults = fullReport;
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
    if (!window.confirm(`Are you sure you want to delete patient screening ${patientId}?`)) return;
    try {
      await deleteReport(reportId);
      setReports((prev) => prev.filter((r) => r.id !== reportId));
      const newStats = await getClinicalStats();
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

  return (
    <>
      <ClinicalNavbar />
      <div className="screen">
        <div className="registry-container">
          
          {/* Header */}
          <div className="registry-header-row">
            <div>
              <div className="hero-pill" style={{ display: 'inline-flex', marginBottom: '8px' }}>
                <span>●</span> SQLite Clinical Registry Active
              </div>
              <h1 className="section-title">Patient Screening Archive</h1>
              <p className="section-subtitle">
                Centralized ophthalmic triage records, AI risk stratifications, and diagnostic dossiers.
              </p>
            </div>
            <div>
              <button className="btn-primary-glow" onClick={() => navigate('/capture')}>
                + New Patient Screening
              </button>
            </div>
          </div>

          {/* Clinical KPI Metrics Bar */}
          <div className="kpi-grid">
            <div className="kpi-card">
              <span className="kpi-label">Total Screenings</span>
              <span className="kpi-value">{stats.total_screenings || 0}</span>
              <span className="kpi-sub">Archived patient records</span>
            </div>
            <div className="kpi-card danger">
              <span className="kpi-label">Priority Attention</span>
              <span className="kpi-value">{stats.high_priority_cases || 0}</span>
              <span className="kpi-sub">Urgent ophthalmic / CVD referral</span>
            </div>
            <div className="kpi-card warning">
              <span className="kpi-label">Diabetic Retinopathy</span>
              <span className="kpi-value">{stats.dr_positive_cases || 0}</span>
              <span className="kpi-sub">ETDRS Grade 1–4 detected</span>
            </div>
            <div className="kpi-card info">
              <span className="kpi-label">Glaucoma Suspects</span>
              <span className="kpi-value">{stats.glaucoma_suspects || 0}</span>
              <span className="kpi-sub">CDR ≥ 0.50 or ISNT violation</span>
            </div>
          </div>

          {/* Search and Filters Bar */}
          <div className="registry-controls-bar">
            <form onSubmit={handleSearch} className="search-form">
              <input
                type="text"
                placeholder="Search by Patient ID or pathology keyword..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="search-input"
              />
              <button type="submit" className="search-btn">
                Search
              </button>
              {searchTerm && (
                <button
                  type="button"
                  className="search-clear-btn"
                  onClick={() => {
                    setSearchTerm('');
                    loadData('');
                  }}
                >
                  Clear
                </button>
              )}
            </form>

            <div className="filter-pills">
              <button
                className={`filter-pill ${filterTier === 'ALL' ? 'active' : ''}`}
                onClick={() => setFilterTier('ALL')}
              >
                All Records ({reports.length})
              </button>
              <button
                className={`filter-pill ${filterTier === 'HIGH' ? 'active' : ''}`}
                onClick={() => setFilterTier('HIGH')}
              >
                High Priority
              </button>
              <button
                className={`filter-pill ${filterTier === 'MODERATE' ? 'active' : ''}`}
                onClick={() => setFilterTier('MODERATE')}
              >
                Monitoring
              </button>
              <button
                className={`filter-pill ${filterTier === 'NORMAL' ? 'active' : ''}`}
                onClick={() => setFilterTier('NORMAL')}
              >
                Routine
              </button>
            </div>
          </div>

          {/* Patient Screenings Table */}
          {loading ? (
            <div className="loading-registry">
              <div className="pulse-dot" style={{ width: '16px', height: '16px' }}></div>
              <p>Loading clinical archive from SQLite database...</p>
            </div>
          ) : filteredReports.length === 0 ? (
            <div className="empty-registry">
              <span style={{ fontSize: '36px' }}>📋</span>
              <h3>No screening records found</h3>
              <p>Start a new bilateral fundus triage scan to record patient results.</p>
              <button className="btn-primary-glow" style={{ marginTop: '14px' }} onClick={() => navigate('/capture')}>
                Begin New Scan
              </button>
            </div>
          ) : (
            <div className="registry-table-wrap">
              <table className="registry-table">
                <thead>
                  <tr>
                    <th>Patient ID</th>
                    <th>Date & Time</th>
                    <th>Demographics</th>
                    <th>Triage Urgency</th>
                    <th>Diabetic Retinopathy</th>
                    <th>Glaucoma CDR</th>
                    <th>Cardio / Renal Risk</th>
                    <th style={{ textAlign: 'right' }}>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredReports.map((r) => (
                    <tr key={r.id} onClick={() => handleOpenDossier(r.id)} className="clickable-row">
                      <td>
                        <strong className="table-patient-id">{r.patient_id}</strong>
                      </td>
                      <td style={{ color: 'var(--text-muted)', fontSize: '13px' }}>
                        {r.timestamp}
                      </td>
                      <td>
                        {r.age}y • {r.gender} • <span style={{ color: 'var(--text-dim)' }}>BP: {r.blood_pressure || '--'}</span>
                      </td>
                      <td>
                        <span className={`triage-badge-pill ${r.triage_badge || 'NORMAL'}`}>
                          {r.triage_badge || 'NORMAL'}
                        </span>
                      </td>
                      <td>
                        <span className={`grade-tag grade-${r.dr_grade !== undefined ? r.dr_grade : 0}`}>
                          Grade {r.dr_grade}: {r.dr_stage_name || 'Normal'}
                        </span>
                      </td>
                      <td>
                        <strong>{r.glaucoma_cdr ?? '—'}</strong>
                        <span style={{ fontSize: '11px', color: 'var(--text-dim)', marginLeft: '4px' }}>
                          ({r.glaucoma_cdr == null ? 'Not measured' : r.glaucoma_cdr >= 0.5 ? 'Elevated' : 'Normal'})
                        </span>
                      </td>
                      <td>
                        <span style={{ color: r.heart_risk_score > 60 ? 'var(--rose-danger)' : 'var(--emerald-success)', fontWeight: '600' }}>
                          {r.heart_risk_score ? `${Math.round(r.heart_risk_score)}% CVD` : '--'}
                        </span>
                        {' • '}
                        <span style={{ color: r.kidney_risk_score > 60 ? 'var(--rose-danger)' : 'var(--emerald-success)', fontWeight: '600' }}>
                          {r.kidney_risk_score ? `${Math.round(r.kidney_risk_score)}% Renal` : '--'}
                        </span>
                      </td>
                      <td style={{ textAlign: 'right' }}>
                        <button
                          className="btn-table-action"
                          disabled={actionLoadingId === r.id}
                          onClick={(e) => {
                            e.stopPropagation();
                            handleOpenDossier(r.id);
                          }}
                        >
                          {actionLoadingId === r.id ? 'Loading...' : 'Open Dossier →'}
                        </button>
                        <button
                          className="btn-table-delete"
                          onClick={(e) => handleDelete(e, r.id, r.patient_id)}
                          title="Delete screening record"
                        >
                          ✕
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

        </div>
      </div>
    </>
  );
}

export default History;
