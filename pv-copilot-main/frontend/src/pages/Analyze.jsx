import { useState } from 'react'
import { api } from '../api.js'
import { Card, Kv, Badge, SeriousBadge, Spinner, Banner } from '../components/ui.jsx'

export default function Analyze({ status }) {
  const [narrative, setNarrative] = useState('')
  const [caseId, setCaseId] = useState('PV-2026-00125')
  const [reportDate, setReportDate] = useState('06-Jun-2026')
  const [file, setFile] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [activeIdx, setActiveIdx] = useState(0)
  const [searchQuery, setSearchQuery] = useState('')
  const [downloadingZip, setDownloadingZip] = useState(false)

  const sample = 'Patient ID: P0125.\n' +
    'A 76-year-old male patient received Levofloxacin therapy (500 mg oral daily) for a urinary tract infection. ' +
    'Two days later, he developed nephritis, acute kidney injury, and sepsis. The patient required hospitalization ' +
    'and Levofloxacin was discontinued. He was also taking Concomitant Aspirin 81 mg oral daily for cardiovascular protection.\n\n' +
    'Case ID: P0126.\n' +
    'A 45-year-old female experienced mild skin rash after taking Amoxicillin 500 mg orally. The rash resolved without intervention.'

  async function analyze() {
    setLoading(true); setError(''); setResult(null); setActiveIdx(0); setSearchQuery('')
    try {
      const res = file
        ? await api.analyzeUpload(file, caseId, reportDate)
        : await api.analyze(narrative, caseId, reportDate)
      setResult(res)
    } catch (e) { 
      setError(String(e.message || e)) 
    } finally { 
      setLoading(false) 
    }
  }

  const handleDownloadAll = async () => {
    if (!result?.reports) return
    setDownloadingZip(true)
    try {
      const rowIds = result.reports.map(r => r.id).filter(Boolean)
      if (rowIds.length === 0) return
      const blob = await api.downloadAll(rowIds)
      const url = window.URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.setAttribute('download', 'all_patient_reports.zip')
      document.body.appendChild(link)
      link.click()
      link.parentNode.removeChild(link)
    } catch (e) {
      alert('Failed to download ZIP: ' + e.message)
    } finally {
      setDownloadingZip(false)
    }
  }

  // Filter reports locally
  const reports = result?.reports || []
  const filteredReports = reports.filter(r => {
    const patientId = String(r.entities?.patient_id || '')
    const caseIdVal = String(r.report?.case_information?.['Case ID'] || r.case_id || '')
    return !searchQuery || 
           patientId.toLowerCase().includes(searchQuery.toLowerCase()) || 
           caseIdVal.toLowerCase().includes(searchQuery.toLowerCase())
  })

  // Safe active bounds check
  const activeReport = filteredReports[activeIdx] || null

  return (
    <div className="page">
      <section className="hero">
        <div className="grid-bg" /><div className="glow" />
        <div className="hero-inner">
          <span className="eyebrow">✦ Pharmacovigilance AI Copilot Workspace</span>
          <h1>Turn medical narratives into<br />compliant clinical PV safety reports.</h1>
          <p>Extract detailed entity attributes, retrieve similar FAERS cases via hybrid search,
             and compile structured reports in seconds — with full multi-patient support.</p>
          <div className="pills">
            <span className="pill">FDA FAERS 2026Q1</span>
            <span className="pill">FAISS CPU + BM25 Hybrid</span>
            <span className="pill">ThreadPool Parallel Processing</span>
            <span className="pill">ICH E2A Standard</span>
          </div>
        </div>
      </section>

      <Card title="Case processing desk" right={
        <button className="link" onClick={() => { setFile(null); setNarrative(sample); }}>Use Sample (Multi-Patient)</button>
      }>
        <label>Adverse event narrative / discharge summary</label>
        <textarea rows={6} value={narrative} onChange={(ev) => { setFile(null); setNarrative(ev.target.value); }}
          placeholder="Describe the patient demographics, suspect drugs, doses, routes, adverse reactions, and clinical outcomes…" />
        <div className="row">
          <div>
            <label>Or upload report (TXT/PDF/DOCX)</label>
            <input type="file" accept=".txt,.pdf,.docx"
              onChange={(ev) => { setNarrative(''); setFile(ev.target.files?.[0] || null); }} />
          </div>
          <div><label>Case ID Base</label>
            <input value={caseId} onChange={(ev) => setCaseId(ev.target.value)} /></div>
          <div><label>Report Date</label>
            <input value={reportDate} onChange={(ev) => setReportDate(ev.target.value)} /></div>
        </div>
        <button className="primary" disabled={loading || (!narrative.trim() && !file)} onClick={analyze}>
          {loading ? 'Analyzing…' : '🔬 Process Case Report'}
        </button>
        {loading && <Spinner label="Splitting patients · running hybrid search · generating clinical reports concurrently…" />}
        {error && <Banner kind="error">{error}</Banner>}
      </Card>

      {result && (
        <>
          {/* 1. Statistics */}
          <Card title="📊 Current Upload Statistics">
            <div className="stat-row">
              <div className="stat"><span>Documents Processed</span><b>{result.stats?.documents_processed}</b></div>
              <div className="stat"><span>Cases Found</span><b>{result.stats?.cases_found}</b></div>
              <div className="stat"><span>Reports Generated</span><b>{result.stats?.reports_generated}</b></div>
            </div>
          </Card>

          {/* 2. Local Search filter */}
          <Card>
            <label>🔍 Search current cases</label>
            <input 
              placeholder="Search by Patient ID or Case ID..." 
              value={searchQuery}
              onChange={(ev) => { setSearchQuery(ev.target.value); setActiveIdx(0); }} 
            />
          </Card>

          {/* 3. Patient Report Viewer navigation */}
          {filteredReports.length === 0 ? (
            <Banner kind="warn">No reports match your search query.</Banner>
          ) : (
            activeReport && (
              <>
                <Card>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                    <button 
                      className="primary" 
                      style={{ marginTop: 0 }}
                      disabled={activeIdx === 0} 
                      onClick={() => setActiveIdx(prev => prev - 1)}
                    >
                      ⬅️ Previous Patient
                    </button>
                    <h3 style={{ margin: 0 }}>
                      Patient Report {activeIdx + 1} of {filteredReports.length}
                    </h3>
                    <button 
                      className="primary" 
                      style={{ marginTop: 0 }}
                      disabled={activeIdx === filteredReports.length - 1} 
                      onClick={() => setActiveIdx(prev => prev + 1)}
                    >
                      Next Patient ➡️
                    </button>
                  </div>
                </Card>

                {/* 4. Structured report views (10 Sections) */}
                {activeReport.error ? (
                  <Banner kind="error">
                    <strong>{activeReport.error}</strong>
                    <p style={{ marginTop: '0.4rem', fontSize: '0.9rem', color: 'inherit' }}>
                      Please ensure that your case narrative contains valid drug names and reactions/symptoms to successfully generate a structured report.
                    </p>
                  </Banner>
                ) : (
                  <>
                    <div className="final" style={{ marginBottom: '1.1rem', background: activeReport.report.final_classification.includes('Serious') ? 'var(--red-bg)' : 'var(--green-bg)', color: activeReport.report.final_classification.includes('Serious') ? 'var(--red)' : 'var(--green)', borderColor: activeReport.report.final_classification.includes('Serious') ? 'var(--red)' : 'var(--green)' }}>
                      {activeReport.report.final_classification}
                    </div>

                    <div className="cols">
                  <Card title="1. Case Information">
                    <div className="grid">
                      <Kv k="Case ID" v={activeReport.report.case_information['Case ID']} />
                      <Kv k="Report Type" v={activeReport.report.case_information['Report Type']} />
                      <Kv k="Report Date" v={activeReport.report.case_information['Report Date']} />
                    </div>
                    <div className="grid">
                      <Kv k="Seriousness" v={activeReport.report.case_information['Seriousness']} />
                      <Kv k="Case Status" v={activeReport.report.case_information['Case Status']} />
                      <Kv k="Source" v={activeReport.report.generated_by} />
                    </div>
                  </Card>

                  <Card title="2. Patient Information">
                    <div className="grid">
                      <Kv k="Patient ID" v={activeReport.report.patient_information['Patient ID']} />
                      <Kv k="Age" v={activeReport.report.patient_information['Age']} />
                      <Kv k="Gender" v={activeReport.report.patient_information['Gender']} />
                    </div>
                    <p><b>Weight:</b> {activeReport.report.patient_information['Weight']}</p>
                    <p><b>Medical History:</b> {activeReport.report.patient_information['Medical History']}</p>
                  </Card>
                </div>

                {/* Section 3: Suspected Drugs table */}
                <Card title="3. Suspected Drug Information">
                  <table className="table">
                    <thead>
                      <tr>
                        <th>Drug Name</th>
                        <th>Route</th>
                        <th>Dose</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeReport.report.suspected_drugs.map((d, i) => (
                        <tr key={i}>
                          <td>{d['Drug Name']}</td>
                          <td>{d['Route']}</td>
                          <td>{d['Dose']}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </Card>

                {/* Section 4: All Drugs table */}
                <Card title="4. All Drug Information">
                  <table className="table">
                    <thead>
                      <tr>
                        <th>Drug Name</th>
                        <th>Route</th>
                        <th>Dose</th>
                        <th>Role Code</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeReport.report.all_drugs.map((d, i) => (
                        <tr key={i}>
                          <td>{d['Drug Name']}</td>
                          <td>{d['Route']}</td>
                          <td>{d['Dose']}</td>
                          <td><Badge kind={d['Role Code'] === 'PS' ? 'red' : 'gray'}>{d['Role Code']}</Badge></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </Card>

                {/* Section 5: Adverse Event Details */}
                <Card title="5. Adverse Event Details">
                  <div className="grid">
                    <Kv k="Adverse Events" v={activeReport.report.adverse_event_details['Adverse Event']} />
                    <Kv k="Event Onset Date" v={activeReport.report.adverse_event_details['Event Start Date']} />
                    <Kv k="Outcome" v={activeReport.report.adverse_event_details['Outcome']} />
                  </div>
                  <div className="grid">
                    <Kv k="Severity" v={activeReport.report.adverse_event_details['Severity']} />
                    <Kv k="Action Taken" v={activeReport.report.adverse_event_details['Action Taken']} />
                    <Kv k="Seriousness" v={activeReport.report.adverse_event_details['Seriousness']} />
                  </div>
                </Card>

                {/* Section 6: Narrative Summary */}
                <Card title="6. Clinical Narrative Summary">
                  <div className="banner info">{activeReport.report.narrative_summary}</div>
                </Card>

                <div className="cols">
                  {/* Section 7: Seriousness Assessment */}
                  <Card title="7. Seriousness Assessment">
                    <p><b>Hospitalization:</b> {activeReport.report.seriousness_assessment['Hospitalization']}</p>
                    <p><b>Life Threatening:</b> {activeReport.report.seriousness_assessment['Life Threatening']}</p>
                    <p><b>Disability:</b> {activeReport.report.seriousness_assessment['Disability']}</p>
                    <p><b>Death:</b> {activeReport.report.seriousness_assessment['Death']}</p>
                    <p className="muted"><b>Rationale:</b> {activeReport.report.seriousness_assessment['Rationale']}</p>
                  </Card>

                  {/* Section 8: Causality Assessment */}
                  <Card title="8. Causality Assessment">
                    <p><b>Suspected Relationship:</b> <Badge kind="blue">{activeReport.report.causality_assessment['Suspected Relationship']}</Badge></p>
                    <p><b>Confidence Score:</b> <b>{activeReport.report.causality_assessment['Confidence Score']}</b></p>
                    <p><b>Drug-Event Statement:</b> {activeReport.report.causality_assessment['Drug-Event Relationship']}</p>
                  </Card>
                </div>

                {/* Section 9: Safety Insights */}
                <Card title="9. Safety Insights">
                  <ul>
                    {activeReport.report.ai_safety_insights.map((insight, idx) => (
                      <li key={idx}>{insight}</li>
                    ))}
                  </ul>
                </Card>

                {/* Similar cases RAG context */}
                <Card title={`📚 Similar Historical FAERS Cases (${activeReport.report.similar_cases?.length || 0})`}>
                  {activeReport.report.similar_cases?.map((c, i) => (
                    <details key={i}>
                      <summary>
                        <span>Case ID: {c.case_id}</span>
                        <Badge kind="gray">Similarity: {Number(c.similarity).toFixed(2)}</Badge>
                      </summary>
                      <p style={{ fontSize: '0.9rem', color: 'var(--muted-foreground)', marginTop: '0.5rem' }}>{c.text}</p>
                    </details>
                  ))}
                </Card>

                {/* Section 11: Downloads */}
                {activeReport.id && (
                  <Card title="11. Downloads">
                    <div className="downloads">
                      <a href={api.reportUrl(activeReport.id, 'pdf')} target="_blank" rel="noopener noreferrer">📄 Download PDF</a>
                      <a href={api.reportUrl(activeReport.id, 'xlsx')} target="_blank" rel="noopener noreferrer">📊 Download Excel</a>
                      <a href={api.reportUrl(activeReport.id, 'json')} target="_blank" rel="noopener noreferrer">🧾 Download JSON</a>
                    </div>
                  </Card>
                )}
              </>
            )}
          </>
        )
      )}

          {/* Download all reports ZIP */}
          <Card title="🗄️ Batch Export">
            <button 
              className="primary" 
              disabled={downloadingZip || reports.length === 0} 
              onClick={handleDownloadAll}
            >
              {downloadingZip ? 'Compiling ZIP...' : '🗃️ Download All Reports (ZIP)'}
            </button>
          </Card>
        </>
      )}
    </div>
  )
}
