import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import ClinicalNavbar from '../components/ClinicalNavbar';
import FundusViewer from '../components/FundusViewer';
import { validateScanImage } from '../services/api';
import { clearScan, saveEye, saveForm } from '../services/scanSession';
import './Landing.css';

const HERO_LAYERS = [
  { key: 'photo', label: 'Photo only', src: '/hero/photo.jpg', swatch: '10% 45%' },
  {
    key: 'lesions', label: 'Lesions', src: '/hero/lesions.jpg', swatch: '52% 48%',
    legend: [
      { colour: '#00e5ff', label: 'Microaneurysm' },
      { colour: '#ff2a2a', label: 'Haemorrhage' },
      { colour: '#ffe600', label: 'Hard exudate' },
    ],
    note: 'Red and bright lesions are what diabetic retinopathy is graded on.',
  },
  {
    key: 'vessels', label: 'Vessels', src: '/hero/vessels.jpg', swatch: '22% 30%',
    legend: [{ colour: '#56c214', label: 'Traced vessel' }],
    note: 'A U-Net trained on 800 expert-traced photos finds the vessel network.',
  },
  {
    key: 'av', label: 'Arteries and veins', src: '/hero/arteries-veins.jpg', swatch: '4% 62%',
    legend: [{ colour: '#ff2a2a', label: 'Artery' }, { colour: '#2a5bff', label: 'Vein' }],
    note: 'Vessel widths near the optic disc give the artery-to-vein ratio, a sign of high blood pressure.',
  },
  {
    key: 'disc', label: 'Optic disc and cup', src: '/hero/disc.jpg', swatch: '8% 46%',
    legend: [{ colour: '#3bd23b', label: 'Disc edge' }, { colour: '#ff2a2a', label: 'Cup edge' }, { colour: '#ffd23a', label: 'Rim' }],
    note: 'A large cup compared with the disc is a glaucoma warning sign.',
  },
  {
    key: 'redfree', label: 'Red-free', src: '/hero/red-free.jpg', swatch: '20% 45%',
    note: 'The green channel alone, as with a red-free filter: vessels and red lesions stand out.',
  },
];

const CHECKS = [
  {
    name: 'Diabetic retinopathy',
    measured: 'Microaneurysms, haemorrhages, hard exudates and cotton-wool spots, counted per eye and per quadrant',
    reported: 'International Clinical DR scale, grades 0 to 3',
    limits: 'Proliferative disease and macular oedema',
  },
  {
    name: 'Glaucoma suspect',
    measured: 'Optic disc and cup outlines, vertical cup-to-disc ratio, rim width by quadrant',
    reported: 'Suspect or not, with the ratio for each eye',
    limits: 'Eye pressure, visual field and nerve fibre layer',
  },
  {
    name: 'Hypertensive signs',
    measured: 'Artery and vein widths near the disc, haemorrhage and exudate pattern',
    reported: 'Artery-to-vein ratio and the signs found',
    limits: 'AV nicking and disc swelling',
  },
  {
    name: 'Heart and kidney risk',
    measured: 'Age, sex, blood pressure, smoking, BMI or cholesterol, diabetes and medical history',
    reported: 'WHO 10-year heart attack and stroke risk, and the SCORED kidney disease screen',
    limits: 'The research network that reads the photos is shown separately and is not validated',
  },
];

function Landing() {
  const navigate = useNavigate();
  const [demoError, setDemoError] = useState(null);

  // Demo: the bundled sample photos go through the same server-side quality
  // check as any upload, and the scan is saved as a demo record.
  const handleLaunchPitchDemo = async () => {
    setDemoError(null);
    try {
      await clearScan();
      for (const side of ['left', 'right']) {
        const resp = await fetch(`/samples/sample_dr_${side}.png`);
        const file = new File([await resp.blob()], `sample_dr_${side}.png`, { type: 'image/png' });
        const validation = await validateScanImage(file);
        if (!validation.valid) {
          setDemoError(validation.reason || 'The demo images could not be checked.');
          return;
        }
        await saveEye(side, { file, validation, source: 'sample' });
      }
      await saveForm({
        patientId: 'DEMO-0001',
        age: 58,
        gender: 'male',
        smoking: 'former',
        alcohol: 'occasional',
        family_history: true,
        diabetes: true,
        diabetes_type: 'type2',
        height: 174,
        weight: 84,
        blood_pressure: '142/88',
        preset: true,
      });
      navigate('/analysing');
    } catch (e) {
      navigate('/capture');
    }
  };

  return (
    <>
      <ClinicalNavbar onFastDemo={handleLaunchPitchDemo} />
      <main className="page landing">
        <section className="hero" aria-labelledby="hero-title">
          <div className="hero-chart">
            <h1 id="hero-title" className="chart" aria-label="OcuScan reads the retina of both eyes in seconds">
              <span className="chart-line l1" aria-hidden="true">OCU</span>
              <span className="chart-line l2" aria-hidden="true">SCAN</span>
              <span className="chart-line l3" aria-hidden="true">READS THE RETINA</span>
              <span className="chart-line l4" aria-hidden="true">OF BOTH EYES</span>
              <span className="chart-line l5" aria-hidden="true">IN SECONDS</span>
            </h1>
            <p className="hero-text">
              Upload a colour fundus photo of each eye. OcuScan traces the vessels, measures the optic
              disc and cup, finds haemorrhages and exudates, and turns them into a screening report.
            </p>
            <div className="hero-actions">
              <button type="button" className="btn" onClick={() => navigate('/capture')}>
                Screen a patient
              </button>
              <button type="button" className="btn btn-quiet" onClick={handleLaunchPitchDemo}>
                Run the demo case
              </button>
            </div>
            {demoError && (
              <p role="alert" className="hero-error">Demo could not start: {demoError}</p>
            )}
            <p className="hero-note">Research prototype. Not a medical device and not for diagnosis.</p>
          </div>

          <figure className="hero-viewer">
            <FundusViewer
              layers={HERO_LAYERS}
              initialLens={{ x: 54, y: 52 }}
              lensRadius={21}
              label="Look for"
              stageLabel="Sample left-eye photo with diabetic retinopathy"
            />
            <figcaption className="hero-caption">
              Sample photo. Move across the retina to see what OcuScan picks out.
            </figcaption>
          </figure>
        </section>

        <section className="checks" aria-labelledby="checks-title">
          <h2 id="checks-title" className="section-title">What a screening checks</h2>
          <table className="checks-table">
            <thead>
              <tr>
                <th scope="col">Condition</th>
                <th scope="col">What is measured</th>
                <th scope="col">How it is reported</th>
                <th scope="col">Not covered</th>
              </tr>
            </thead>
            <tbody>
              {CHECKS.map((c) => (
                <tr key={c.name}>
                  <th scope="row">{c.name}</th>
                  <td>{c.measured}</td>
                  <td>{c.reported}</td>
                  <td className="muted">{c.limits}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        <section className="how" aria-labelledby="how-title">
          <h2 id="how-title" className="section-title">How a screening runs</h2>
          <ol className="how-steps">
            <li>
              <h3>Photograph both eyes</h3>
              <p>PNG or JPEG fundus photos. Each one is quality-checked before it is accepted.</p>
            </li>
            <li>
              <h3>Add the patient</h3>
              <p>Age, sex and a few health details. Anything not known can be left blank.</p>
            </li>
            <li>
              <h3>Analysis</h3>
              <p>About five seconds per scan on a laptop. Progress is shown step by step.</p>
            </li>
            <li>
              <h3>Report</h3>
              <p>Findings for each eye, the overlays behind them, and a suggested next step.</p>
            </li>
          </ol>
        </section>
      </main>
    </>
  );
}

export default Landing;
