import { useState } from "react";
import { queryImage, downloadReport } from "../../api/client";
import {
  Send,
  Terminal,
  Sparkles,
  CheckCircle2,
  AlertTriangle,
  FileText,
  FileJson,
  Layers,
  Activity,
  Cpu,
  Radio,
  ChevronDown,
  ChevronRight
} from "lucide-react";

export default function AIQueryPanel({ uploadInfo, onResult }) {
  const [query, setQuery] = useState("");
  const [state, setState] = useState("idle");
  const [localResult, setLocalResult] = useState(null);
  const [error, setError] = useState(null);
  const [downloading, setDownloading] = useState(null);
  const [traceExpanded, setTraceExpanded] = useState(true);

  const isCrossModal = uploadInfo?.mode === "cross_modal";
  const isBiTemporal = uploadInfo?.mode === "bi_temporal";

  const validateInputs = () => {
    if (isCrossModal) {
      if (!uploadInfo?.opticalInfo?.image_id) {
        return "No optical image selected.";
      }
      if (!uploadInfo?.sarInfo?.image_id) {
        return "No SAR image selected.";
      }
    } else if (isBiTemporal) {
      if (!uploadInfo?.beforeInfo?.image_id) {
        return "No Image A (T1) selected.";
      }
      if (!uploadInfo?.afterInfo?.image_id) {
        return "No Image B (T2) selected.";
      }
    } else {
      if (!uploadInfo?.image_id) {
        return "No image selected.";
      }
    }

    if (!query.trim()) {
      return "Please enter a question.";
    }

    return null;
  };

  const handleSubmit = async (e) => {
    e?.preventDefault();
    const validationError = validateInputs();
    if (validationError) {
      setError(validationError);
      setState("error");
      return;
    }

    if (state === "analyzing") return;

    setState("analyzing");
    setError(null);
    setLocalResult(null);

    try {
      const res = await queryImage(uploadInfo, query.trim());
      setLocalResult(res);
      onResult(res);
      setState("result");
    } catch (err) {
      setError(err.message || "Analysis failed.");
      setState("error");
    }
  };

  const handleDownloadReport = async (format) => {
    if (!localResult) return;
    setDownloading(format);
    try {
      let assetsList = [];
      if (isCrossModal) {
        if (uploadInfo?.opticalInfo) {
          assetsList.push({ ...uploadInfo.opticalInfo, modality: "optical" });
        }
        if (uploadInfo?.sarInfo) {
          assetsList.push({ ...uploadInfo.sarInfo, modality: "sar" });
        }
      } else if (isBiTemporal) {
        if (uploadInfo?.beforeInfo) assetsList.push({ ...uploadInfo.beforeInfo, label: "T1" });
        if (uploadInfo?.afterInfo) assetsList.push({ ...uploadInfo.afterInfo, label: "T2" });
      } else if (uploadInfo) {
        assetsList.push(uploadInfo);
      }

      const blob = await downloadReport(
        {
          query: query || "Remote-Sensing Intelligence Query",
          response: localResult,
          format: format,
          asset_info: assetsList,
        },
        format
      );
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `satquery_${format}_report_${Date.now()}.${format}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
    } catch (err) {
      console.error("Report download error:", err);
      alert(`Report download failed: ${err.message}`);
    } finally {
      setDownloading(null);
    }
  };

  const crossModalSuggestions = [
    "What features are visible in optical reflectance versus SAR backscatter?",
    "Compare optical land cover with SAR radar backscatter.",
    "Verify built-up structures and water boundaries across optical and SAR modalities."
  ];

  const defaultSuggestions = isBiTemporal
    ? [
        "Detect changes between these two images.",
        "What changed between the two observations?",
        "Identify structural or land-cover changes."
      ]
    : [
        "What buildings are visible here?",
        "Classify the dominant land cover.",
        "Identify roads and major infrastructure."
      ];

  const suggestions = isCrossModal ? crossModalSuggestions : defaultSuggestions;

  const isCrossModalResult =
    localResult?.query_type === "optical_sar_analysis" ||
    isCrossModal ||
    Boolean(localResult?.metadata?.fused_evidence || localResult?.metadata?.optical_evidence);

  const opticalEvidence =
    localResult?.metadata?.optical_evidence ||
    localResult?.metadata?.fused_evidence?.optical_evidence ||
    localResult?.spatial_evidence?.optical_evidence;

  const sarEvidence =
    localResult?.metadata?.sar_evidence ||
    localResult?.metadata?.fused_evidence?.sar_evidence ||
    localResult?.spatial_evidence?.sar_evidence;

  const executionTrace = localResult?.execution_trace || localResult?.metadata?.execution_trace;
  const isDegraded =
    localResult?.metadata?.execution_status === "degraded" ||
    executionTrace?.execution_status === "degraded";

  return (
    <div className="query-panel glass-panel">
      <div className="panel-header">
        <h3 className="tech-label">
          {isCrossModal ? "OPTICAL + SAR CROSS-MODAL ANALYSIS" : "ASK SATQUERY"}
        </h3>
      </div>

      <div className="query-content">
        {!localResult && state !== "analyzing" && (
          <div className="suggestions">
            <span className="tech-label">RECOMMENDED QUERIES</span>
            {suggestions.map((s, i) => (
              <button key={i} className="suggestion-chip" onClick={() => setQuery(s)}>
                {s}
              </button>
            ))}
          </div>
        )}

        {state === "analyzing" && (
          <div className="analyzing-loader">
            <div className="scanning-bar"></div>
            <div className="loader-text">
              <span className="tech-label">
                {isCrossModal ? "RUNNING OPTICAL-SAR CROSS-MODAL FUSION" : "ANALYZING IMAGERY"}
              </span>
              <p>Executing agent orchestration and specialist reasoning...</p>
            </div>
          </div>
        )}

        {state === "error" && (
          <div className="error-card">
            <AlertTriangle className="text-danger" size={20} />
            <div className="error-text">
              <span className="tech-label text-danger">VALIDATION / ANALYSIS NOTICE</span>
              <p>{error}</p>
            </div>
          </div>
        )}

        {state === "result" && localResult && (
          <div className="result-card">
            <div className="result-header">
              <div className="result-title">
                <CheckCircle2 className="text-success" size={18} />
                <span className="tech-label">
                  {isCrossModalResult ? "CROSS-MODAL ANALYSIS COMPLETE" : "ANALYSIS COMPLETE"}
                </span>
              </div>
              <div className="badge-group">
                {isDegraded && (
                  <span className="status-badge degraded-badge">
                    DEGRADED
                  </span>
                )}
                <span className={`confidence-badge ${typeof localResult.confidence === 'number' ? 'calibrated' : 'uncalibrated'}`}>
                  {(() => {
                    const conf = localResult.confidence;
                    const status = localResult.metadata?.confidence_status ||
                                   (localResult.metadata?.model_info?.calibrated_confidence === false ? "UNCALIBRATED" : null) ||
                                   localResult.metadata?.confidence_type;
                    if (typeof conf === 'number' && !isNaN(conf)) {
                      const pct = (conf * 100).toFixed(1);
                      return `${pct}% CONF${status ? ` (${status.toUpperCase()})` : ''}`;
                    }
                    if (status) {
                      return status.toUpperCase();
                    }
                    return "UNCALIBRATED";
                  })()}
                </span>
              </div>
            </div>

            {/* Cross-Modal Dual Evidence Layout */}
            {isCrossModalResult ? (
              <div className="crossmodal-evidence-container">
                <div className="evidence-columns">
                  {/* Optical Evidence */}
                  <div className="evidence-column optical-column">
                    <div className="column-header">
                      <Layers size={14} className="text-accent" />
                      <span className="tech-label">OPTICAL EVIDENCE</span>
                    </div>
                    {opticalEvidence ? (
                      <div className="evidence-fields">
                        <div className="ev-field">
                          <span className="tech-label">Dimensions:</span>
                          <span className="ev-val">
                            {opticalEvidence.dimensions ? `${opticalEvidence.dimensions[0]}×${opticalEvidence.dimensions[1]}` : "N/A"}
                          </span>
                        </div>
                        <div className="ev-field">
                          <span className="tech-label">Bands:</span>
                          <span className="ev-val">{opticalEvidence.bands ?? "N/A"}</span>
                        </div>
                        <div className="ev-field">
                          <span className="tech-label">CRS:</span>
                          <span className="ev-val">{opticalEvidence.crs ?? "EPSG:4326"}</span>
                        </div>
                        {opticalEvidence.mean_reflectance !== undefined && (
                          <div className="ev-field">
                            <span className="tech-label">Reflectance:</span>
                            <span className="ev-val">{opticalEvidence.mean_reflectance.toFixed(4)}</span>
                          </div>
                        )}
                        {opticalEvidence.format && (
                          <div className="ev-field">
                            <span className="tech-label">Format:</span>
                            <span className="ev-val">{opticalEvidence.format}</span>
                          </div>
                        )}
                      </div>
                    ) : (
                      <p className="no-evidence-notice">Evidence not provided by backend.</p>
                    )}
                  </div>

                  {/* SAR Evidence */}
                  <div className="evidence-column sar-column">
                    <div className="column-header">
                      <Radio size={14} className="text-accent" />
                      <span className="tech-label">SAR EVIDENCE</span>
                    </div>
                    {sarEvidence ? (
                      <div className="evidence-fields">
                        <div className="ev-field">
                          <span className="tech-label">Dimensions:</span>
                          <span className="ev-val">
                            {sarEvidence.dimensions ? `${sarEvidence.dimensions[0]}×${sarEvidence.dimensions[1]}` : "N/A"}
                          </span>
                        </div>
                        <div className="ev-field">
                          <span className="tech-label">Bands:</span>
                          <span className="ev-val">{sarEvidence.bands ?? "N/A"}</span>
                        </div>
                        <div className="ev-field">
                          <span className="tech-label">CRS:</span>
                          <span className="ev-val">{sarEvidence.crs ?? "EPSG:4326"}</span>
                        </div>
                        {sarEvidence.mean_backscatter_estimate !== undefined && (
                          <div className="ev-field">
                            <span className="tech-label">Backscatter:</span>
                            <span className="ev-val">{sarEvidence.mean_backscatter_estimate.toFixed(4)}</span>
                          </div>
                        )}
                        {sarEvidence.format && (
                          <div className="ev-field">
                            <span className="tech-label">Format:</span>
                            <span className="ev-val">{sarEvidence.format}</span>
                          </div>
                        )}
                      </div>
                    ) : (
                      <p className="no-evidence-notice">Evidence not provided by backend.</p>
                    )}
                  </div>
                </div>

                {/* Cross-Modal Interpretation */}
                <div className="crossmodal-interpretation">
                  <span className="tech-label interpretation-label">CROSS-MODAL INTERPRETATION</span>
                  <div className="result-answer">
                    <p>{localResult.answer}</p>
                  </div>
                </div>
              </div>
            ) : (
              <>
                {localResult.metadata?.specialist_agreement && (
                  <div
                    className={`specialist-status-badge ${
                      localResult.metadata.specialist_agreement.conflict_detected
                        ? "badge-conflict"
                        : "badge-concordant"
                    }`}
                  >
                    {localResult.metadata.specialist_agreement.conflict_detected ? (
                      <AlertTriangle size={15} />
                    ) : (
                      <CheckCircle2 size={15} />
                    )}
                    <span>
                      {localResult.metadata.specialist_agreement.status_label ||
                        (localResult.metadata.specialist_agreement.conflict_detected
                          ? "CHANGE DETECTED — SPECIALIST CONFLICT"
                          : "CHANGE DETECTED — SPECIALISTS AGREE")}
                    </span>
                  </div>
                )}

                <div className="result-answer">
                  <p>{localResult.answer}</p>
                </div>

                <div className="result-evidence">
                  <span className="tech-label">AI EXPLANATION</span>
                  <ul className="evidence-list">
                    {localResult.metadata?.specialist_agreement && (
                      <li className={localResult.metadata.specialist_agreement.conflict_detected ? "evidence-item-conflict" : "evidence-item-concordant"}>
                        {localResult.metadata.specialist_agreement.conflict_detected ? (
                          <AlertTriangle size={14} className="text-warning" />
                        ) : (
                          <CheckCircle2 size={14} className="text-success" />
                        )}
                        <span>
                          <strong>Specialist Agreement: </strong>
                          {localResult.metadata.specialist_agreement.conflict_detected
                            ? "Conflict detected — resolved via authentic spatial priority (LEVIR-CD ChangeFormer)"
                            : "Concordant specialist evaluation"}
                        </span>
                      </li>
                    )}
                    <li><Sparkles size={14}/> Visual features extracted via {localResult.metadata?.provider || 'model'}</li>
                    {localResult.metadata?.spatial_evidence?.changed_pct !== undefined && (
                      <li><Terminal size={14}/> {localResult.metadata.spatial_evidence.changed_pct.toFixed(2)}% changed area detected</li>
                    )}
                    {localResult.spatial_evidence?.predicted_class && (
                      <li>
                        <Sparkles size={14}/>
                        RS Model Probability: {(localResult.spatial_evidence.prediction_probability * 100).toFixed(1)}% ({localResult.spatial_evidence.predicted_class} — {localResult.spatial_evidence.provenance_status || 'AUTHENTIC_DATA_TRAINED'})
                      </li>
                    )}
                  </ul>
                </div>
              </>
            )}

            {/* Execution Trace Section */}
            {executionTrace && (
              <div className="trace-section">
                <button
                  className="trace-toggle-btn"
                  onClick={() => setTraceExpanded(!traceExpanded)}
                  type="button"
                >
                  <Cpu size={14} className="text-accent" />
                  <span className="tech-label">EXECUTION TRACE</span>
                  {traceExpanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                  {executionTrace.total_duration_ms !== undefined && (
                    <span className="trace-total-ms tech-label">
                      {executionTrace.total_duration_ms.toFixed(1)} ms
                    </span>
                  )}
                </button>

                {traceExpanded && (
                  <div className="trace-timeline">
                    {/* Pipeline Overview */}
                    <div className="trace-pipeline-flow">
                      <span className="pipeline-pill">InputValidator</span>
                      <span className="pipeline-arrow">→</span>
                      <span className="pipeline-pill">Query Router</span>
                      <span className="pipeline-arrow">→</span>
                      <span className="pipeline-pill active">
                        {isCrossModalResult ? "Optical-SAR Specialist" : (executionTrace.selected_specialists?.[0] || "Specialist")}
                      </span>
                      <span className="pipeline-arrow">→</span>
                      <span className="pipeline-pill">Result Fusion</span>
                    </div>

                    {/* Actual execution steps */}
                    <div className="trace-steps-list">
                      {(executionTrace.steps || []).map((step, idx) => (
                        <div key={idx} className={`trace-step-item status-${step.status || 'completed'}`}>
                          <div className="step-header">
                            <Activity size={12} />
                            <span className="step-tool">{step.tool || "Step"}</span>
                            <span className={`step-status-tag ${step.status}`}>{step.status?.toUpperCase() || "OK"}</span>
                            {step.duration_ms !== undefined && (
                              <span className="step-duration">{step.duration_ms.toFixed(1)} ms</span>
                            )}
                          </div>
                          {step.outputs_summary && (
                            <p className="step-summary">{step.outputs_summary}</p>
                          )}
                          {step.provenance && (
                            <span className="step-provenance tech-label">Provenance: {step.provenance}</span>
                          )}
                          {step.warnings && step.warnings.length > 0 && (
                            <div className="step-notices warnings">
                              {step.warnings.map((w, wi) => (
                                <span key={wi}>⚠ {w}</span>
                              ))}
                            </div>
                          )}
                          {step.errors && step.errors.length > 0 && (
                            <div className="step-notices errors">
                              {step.errors.map((err, ei) => (
                                <span key={ei}>✕ {err}</span>
                              ))}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Audit Report Downloads */}
            <div className="report-actions">
              <button
                className="report-btn report-btn-json"
                onClick={() => handleDownloadReport("json")}
                disabled={downloading !== null}
                title="Download complete auditable JSON record"
              >
                <FileJson size={14} />
                {downloading === "json" ? "Exporting JSON..." : "Download JSON Report"}
              </button>
              <button
                className="report-btn report-btn-pdf"
                onClick={() => handleDownloadReport("pdf")}
                disabled={downloading !== null}
                title="Download professional PDF technical report"
              >
                <FileText size={14} />
                {downloading === "pdf" ? "Generating PDF..." : "Download PDF Report"}
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="query-input-section">
        <form onSubmit={handleSubmit} className="query-form-wrapper">
          <div className="query-form">
            <Terminal size={18} className="input-icon" />
            <input
              type="text"
              placeholder={
                isCrossModal
                  ? "Ask about Optical + SAR observations..."
                  : "Ask a question about the satellite scene..."
              }
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                if (error) setError(null);
              }}
              disabled={state === "analyzing"}
              className="query-input"
            />
            <button
              type="submit"
              className="query-submit"
              disabled={state === "analyzing"}
              title="Submit query"
            >
              <Send size={16} />
            </button>
          </div>

          <button
            type="submit"
            className="btn btn-primary btn-analyze-full"
            disabled={state === "analyzing"}
          >
            {state === "analyzing" ? "Analyzing Imagery..." : "Analyze"}
          </button>
        </form>
      </div>
    </div>
  );
}
