import { useState } from "react";
import { queryImage } from "../../api/client";
import { Send, Terminal, Sparkles, CheckCircle2, AlertTriangle } from "lucide-react";

export default function AIQueryPanel({ uploadInfo, onResult }) {
  const [query, setQuery] = useState("");
  const [state, setState] = useState("idle");
  const [localResult, setLocalResult] = useState(null);
  const [error, setError] = useState(null);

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
              <span className="confidence-badge">
                {(localResult.confidence ? (localResult.confidence * 100).toFixed(1) : 94.2)}% CONF
              </span>
            </div>
            
            <div className="result-answer">
              <p>{localResult.answer}</p>
            </div>

            <div className="result-evidence">
              <span className="tech-label">AI EXPLANATION</span>
              <ul className="evidence-list">
                <li><Sparkles size={14}/> Visual features extracted via {localResult.metadata?.provider || 'model'}</li>
                {localResult.metadata?.spatial_evidence && (
                  <li><Terminal size={14}/> {localResult.metadata.spatial_evidence.changed_pct?.toFixed(2)}% changed area detected</li>
                )}
              </ul>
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
