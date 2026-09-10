/**
 * AnalysisPanel.jsx — Right panel: query input, example questions, answer display.
 *
 * States: idle (no image) | analyzing | result | error
 *
 * Requirements met:
 * - Real provider errors are shown clearly — no silent fallback
 * - Mock responses are labelled prominently
 * - Answer metadata (provider, model) always displayed
 * - No confidence scores, counts, or detections are fabricated
 */
import { useState } from "react";
import { queryImage } from "../api/client";
import ExampleQuestions from "./ExampleQuestions";

/**
 * @param {{ uploadInfo: object|null }} props
 */
export default function AnalysisPanel({ uploadInfo }) {
  const [query, setQuery] = useState("");
  const [state, setState] = useState("idle"); // idle | analyzing | result | error
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const imageReady = Boolean(
    uploadInfo?.image_id || (uploadInfo?.image_ids && uploadInfo.image_ids.length > 0)
  );
  const canSubmit = imageReady && query.trim().length > 0 && state !== "analyzing";

  const handleSubmit = async (e) => {
    e?.preventDefault();
    if (!canSubmit) return;

    setState("analyzing");
    setError(null);
    setResult(null);

    try {
      const res = await queryImage(uploadInfo, query.trim());
      setResult(res);
      setState("result");
    } catch (err) {
      // Surface the actual error message from the backend — do not hide it
      setError(err.message || "Analysis failed. Please try again.");
      setState("error");
    }
  };

  const handleExampleSelect = (q) => {
    setQuery(q);
  };

  const handleRetry = () => {
    setState(imageReady ? "idle" : "idle");
    setError(null);
  };

  const isMockResult = result?.metadata?.provider === "mock";

  return (
    <div className="card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <div className="card-title">
        <span>🔭</span> Analysis
      </div>

      {/* ── No image state ──────────────────────────────────────── */}
      {!imageReady && (
        <div className="empty-state">
          <span className="empty-state-icon">🛰️</span>
          <p className="empty-state-text">
            Upload satellite image(s) on the left to begin analysis
          </p>
        </div>
      )}

      {/* ── Query form ─────────────────────────────────────────── */}
      {imageReady && (
        <form id="query-form" onSubmit={handleSubmit}>
          <div className="query-history-label" style={{ marginBottom: "0.4rem" }}>
            <span>✏️</span> Your question
          </div>
          <div className="query-input-wrapper">
            <textarea
              id="query-input"
              className="query-input"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask anything about the satellite imagery…"
              disabled={state === "analyzing"}
              rows={3}
              aria-label="Question about the satellite image"
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === "Enter") handleSubmit();
              }}
            />
          </div>

          <button
            id="ask-btn"
            type="submit"
            className="btn btn-primary"
            disabled={!canSubmit}
            aria-busy={state === "analyzing"}
          >
            {state === "analyzing" ? (
              <>
                <span className="spinner" aria-hidden="true" />
                Analysing…
              </>
            ) : (
              <>🔍 Ask SatQuery AI</>
            )}
          </button>
        </form>
      )}

      {/* ── Analysing animation ─────────────────────────────────── */}
      {state === "analyzing" && (
        <div className="analyzing-state" aria-live="polite" aria-label="Analysing image">
          <div className="analyzing-orb" aria-hidden="true">🤖</div>
          <div className="analyzing-text">Executing specialist model pipeline…</div>
        </div>
      )}

      {/* ── Answer ─────────────────────────────────────────────── */}
      {state === "result" && result && (
        <div
          className="answer-card"
          id="answer-card"
          role="region"
          aria-label="AI Answer"
          style={isMockResult ? { borderColor: "rgba(245,158,11,0.35)", background: "rgba(245,158,11,0.04)" } : {}}
        >
          {/* Mock warning banner */}
          {isMockResult && (
            <div style={{
              background: "rgba(245,158,11,0.12)",
              border: "1px solid rgba(245,158,11,0.4)",
              borderRadius: "var(--radius-sm)",
              padding: "0.5rem 0.75rem",
              fontSize: "0.75rem",
              color: "#fcd34d",
              marginBottom: "0.75rem",
              display: "flex",
              alignItems: "center",
              gap: "0.5rem",
            }}>
              <span>⚠️</span>
              <span>
                <strong>Mock provider active.</strong> This response is NOT based on your image.
                Add your <code style={{ background: "rgba(255,255,255,0.08)", padding: "0 4px", borderRadius: "3px" }}>GEMINI_API_KEY</code> to .env and set{" "}
                <code style={{ background: "rgba(255,255,255,0.08)", padding: "0 4px", borderRadius: "3px" }}>VISION_PROVIDER=gemini</code>.
              </span>
            </div>
          )}

          <div className="answer-header">
            <div className="answer-label">
              <span aria-hidden="true">{isMockResult ? "🔶" : "✨"}</span>
              {isMockResult ? "Mock Response" : "AI Response"}
            </div>
            <span className="query-type-badge">{result.query_type?.replace(/_/g, " ")}</span>
          </div>

          <p id="answer-text" className="answer-text">{result.answer}</p>

          {/* Spatial Evidence Statistics Card (if present) */}
          {result.metadata?.spatial_evidence && (
            <div style={{
              marginTop: "0.85rem",
              padding: "0.75rem 0.85rem",
              background: "var(--bg-elevated)",
              borderRadius: "var(--radius-sm)",
              border: "1px solid var(--border-subtle)",
              display: "flex",
              flexDirection: "column",
              gap: "0.4rem",
              fontSize: "0.78rem",
            }}>
              <div style={{ fontWeight: 600, color: "var(--accent-glow)", display: "flex", alignItems: "center", gap: "0.4rem" }}>
                <span>📊</span> Spatial Statistics ({result.metadata.spatial_evidence.task})
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "0.5rem", marginTop: "0.25rem" }}>
                <div style={{ background: "rgba(0,0,0,0.25)", padding: "0.4rem", borderRadius: "4px", textAlign: "center" }}>
                  <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>Changed Pixels</div>
                  <div style={{ fontSize: "0.95rem", fontWeight: 700, color: "#fff" }}>
                    {result.metadata.spatial_evidence.changed_pixels?.toLocaleString()}
                  </div>
                </div>
                <div style={{ background: "rgba(0,0,0,0.25)", padding: "0.4rem", borderRadius: "4px", textAlign: "center" }}>
                  <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>Total Pixels</div>
                  <div style={{ fontSize: "0.95rem", fontWeight: 700, color: "#fff" }}>
                    {result.metadata.spatial_evidence.total_pixels?.toLocaleString()}
                  </div>
                </div>
                <div style={{ background: "rgba(0,0,0,0.25)", padding: "0.4rem", borderRadius: "4px", textAlign: "center" }}>
                  <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>Changed Area</div>
                  <div style={{ fontSize: "0.95rem", fontWeight: 700, color: "var(--accent-success)" }}>
                    {result.metadata.spatial_evidence.changed_pct?.toFixed(2)}%
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Change Mask Preview (if present) */}
          {result.metadata?.masks && result.metadata.masks.length > 0 && (
            <div className="mask-container" style={{ marginTop: "0.85rem" }}>
              {result.metadata.masks.map((m, idx) => (
                <div key={idx} style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
                  <span style={{ fontSize: "0.75rem", color: "var(--text-secondary)", fontWeight: 500 }}>
                    🎭 Binary Change Mask ({m.model_input_size || "256x256"})
                  </span>
                  <img
                    src={m.url ? (m.url.startsWith("http") ? m.url : `${import.meta.env.VITE_API_URL || ""}${m.url}`) : m.path}
                    alt="Change detection mask"
                    style={{
                      maxWidth: "100%",
                      maxHeight: "260px",
                      borderRadius: "var(--radius-sm)",
                      border: "1px solid var(--border-subtle)",
                      background: "#000",
                      objectFit: "contain",
                    }}
                  />
                </div>
              ))}
            </div>
          )}

          {/* Provider / model footer */}
          <div style={{
            marginTop: "0.75rem",
            paddingTop: "0.75rem",
            borderTop: "1px solid var(--border-subtle)",
            fontSize: "0.72rem",
            color: "var(--text-muted)",
            display: "flex",
            gap: "1.25rem",
            flexWrap: "wrap",
            alignItems: "center",
          }}>
            <span>
              Provider:{" "}
              <strong style={{ color: isMockResult ? "#fcd34d" : "var(--accent-glow)" }}>
                {result.metadata?.provider || result.metadata?.model_info?.name || "specialist"}
              </strong>
            </span>
            {(result.metadata?.model || result.metadata?.model_info?.version) && (
              <span>
                Model:{" "}
                <strong style={{ color: "var(--text-secondary)" }}>
                  {result.metadata?.model || result.metadata?.model_info?.version}
                </strong>
              </span>
            )}
            <span>
              Confidence:{" "}
              <strong style={{ color: "var(--text-secondary)" }}>
                {result.confidence !== null && result.confidence !== undefined ? `${(result.confidence * 100).toFixed(1)}%` : "null (uncalibrated argmax)"}
              </strong>
            </span>
            {result.metadata?.warning && (
              <span style={{ color: "#fcd34d" }}>{result.metadata.warning}</span>
            )}
          </div>
        </div>
      )}

      {/* ── Error ─────────────────────────────────────────────── */}
      {state === "error" && error && (
        <div style={{ display: "flex", flexDirection: "column", gap: "0.65rem" }}>
          <div className="error-banner" role="alert" id="error-banner">
            <span aria-hidden="true">⚠️</span>
            <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
              <strong>Analysis failed</strong>
              <span style={{ opacity: 0.85 }}>{error}</span>
            </div>
          </div>
          <button
            id="retry-btn"
            className="btn"
            onClick={handleRetry}
            style={{
              background: "var(--bg-elevated)",
              border: "1px solid var(--border-subtle)",
              color: "var(--text-secondary)",
              fontSize: "0.82rem",
              padding: "0.5rem 1rem",
              alignSelf: "flex-start",
            }}
          >
            ↺ Try again
          </button>
        </div>
      )}

      {/* ── Example questions ───────────────────────────────────── */}
      {imageReady && (
        <>
          <hr className="divider" />
          <ExampleQuestions
            onSelect={handleExampleSelect}
            disabled={state === "analyzing"}
          />
        </>
      )}
    </div>
  );
}
