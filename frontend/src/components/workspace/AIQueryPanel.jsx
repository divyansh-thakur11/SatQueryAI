import { useState } from "react";
import { queryImage, downloadReport } from "../../api/client";
import { Send, Terminal, Sparkles, CheckCircle2, AlertTriangle, FileText, FileJson } from "lucide-react";

export default function AIQueryPanel({ uploadInfo, onResult }) {
  const [query, setQuery] = useState("");
  const [state, setState] = useState("idle");
  const [localResult, setLocalResult] = useState(null);
  const [error, setError] = useState(null);
  const [downloading, setDownloading] = useState(null);

  const imageReady = Boolean(uploadInfo?.image_id || (uploadInfo?.image_ids && uploadInfo.image_ids.length > 0));

  const handleSubmit = async (e) => {
    e?.preventDefault();
    if (!imageReady || !query.trim() || state === "analyzing") return;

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
      const blob = await downloadReport(
        {
          query: query || "Remote-Sensing Intelligence Query",
          response: localResult,
          format: format,
          asset_info: uploadInfo ? (Array.isArray(uploadInfo) ? uploadInfo : [uploadInfo]) : [],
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

  const suggestions = [
    "What buildings are visible here?",
    "Detect changes between these two images.",
    "Identify roads and major infrastructure."
  ];

  return (
    <div className="query-panel glass-panel">
      <div className="panel-header">
        <h3 className="tech-label">ASK SATQUERY</h3>
      </div>

      <div className="query-content">
        {!localResult && state !== "analyzing" && (
           <div className="suggestions">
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
              <span className="tech-label">ANALYZING IMAGE</span>
              <p>Running multimodal reasoning...</p>
            </div>
          </div>
        )}

        {state === "error" && (
          <div className="error-card">
            <AlertTriangle className="text-danger" size={20} />
            <div className="error-text">
              <span className="tech-label text-danger">ANALYSIS UNAVAILABLE</span>
              <p>{error}</p>
            </div>
          </div>
        )}

        {state === "result" && localResult && (
          <div className="result-card">
            <div className="result-header">
              <div className="result-title">
                <CheckCircle2 className="text-success" size={18} />
                <span className="tech-label">ANALYSIS COMPLETE</span>
              </div>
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
            
            <div className="result-answer">
              <p>{localResult.answer}</p>
            </div>

            <div className="result-evidence">
              <span className="tech-label">AI EXPLANATION</span>
              <ul className="evidence-list">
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
        <form onSubmit={handleSubmit} className="query-form">
          <Terminal size={18} className="input-icon" />
          <input 
            type="text" 
            placeholder={imageReady ? "Ask a question..." : "Upload image first..."}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            disabled={!imageReady || state === "analyzing"}
            className="query-input"
          />
          <button 
            type="submit" 
            className="query-submit" 
            disabled={!imageReady || !query.trim() || state === "analyzing"}
          >
            <Send size={16} />
          </button>
        </form>
      </div>
    </div>
  );
}
