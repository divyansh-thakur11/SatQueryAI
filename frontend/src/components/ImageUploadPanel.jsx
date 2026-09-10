/**
 * ImageUploadPanel.jsx — Left panel: single-image or bi-temporal pair upload.
 *
 * Supports:
 * 1. Single Image mode (default)
 * 2. Bi-Temporal Pair mode (Before T1 + After T2 for Change Detection)
 */
import { useRef, useState } from "react";
import { uploadImage, imageUrl } from "../api/client";

export default function ImageUploadPanel({ onUploaded }) {
  const [mode, setMode] = useState("single"); // "single" | "bi_temporal"

  // Single mode state
  const [singleState, setSingleState] = useState("idle"); // idle | uploading | uploaded | error
  const [singleInfo, setSingleInfo] = useState(null);
  const [singleError, setSingleError] = useState(null);

  // Bi-temporal mode state
  const [beforeState, setBeforeState] = useState("idle");
  const [beforeInfo, setBeforeInfo] = useState(null);
  const [beforeError, setBeforeError] = useState(null);

  const [afterState, setAfterState] = useState("idle");
  const [afterInfo, setAfterInfo] = useState(null);
  const [afterError, setAfterError] = useState(null);

  // Refs for file inputs
  const singleInputRef = useRef(null);
  const beforeInputRef = useRef(null);
  const afterInputRef = useRef(null);

  // ── Handlers ───────────────────────────────────────────────────

  const handleSingleUpload = async (file) => {
    if (!file) return;
    setSingleError(null);
    setSingleState("uploading");
    try {
      const info = await uploadImage(file);
      setSingleInfo(info);
      setSingleState("uploaded");
      onUploaded({ mode: "single", image_id: info.image_id, ...info });
    } catch (err) {
      setSingleError(err.message || "Upload failed");
      setSingleState("error");
    }
  };

  const handleBeforeUpload = async (file) => {
    if (!file) return;
    setBeforeError(null);
    setBeforeState("uploading");
    try {
      const info = await uploadImage(file);
      setBeforeInfo(info);
      setBeforeState("uploaded");
      if (afterInfo) {
        onUploaded({
          mode: "bi_temporal",
          input_type: "BI_TEMPORAL",
          image_id: info.image_id,
          image_ids: [info.image_id, afterInfo.image_id],
          beforeInfo: info,
          afterInfo,
        });
      } else {
        onUploaded(null);
      }
    } catch (err) {
      setBeforeError(err.message || "Before image upload failed");
      setBeforeState("error");
    }
  };

  const handleAfterUpload = async (file) => {
    if (!file) return;
    setAfterError(null);
    setAfterState("uploading");
    try {
      const info = await uploadImage(file);
      setAfterInfo(info);
      setAfterState("uploaded");
      if (beforeInfo) {
        onUploaded({
          mode: "bi_temporal",
          input_type: "BI_TEMPORAL",
          image_id: beforeInfo.image_id,
          image_ids: [beforeInfo.image_id, info.image_id],
          beforeInfo,
          afterInfo: info,
        });
      } else {
        onUploaded(null);
      }
    } catch (err) {
      setAfterError(err.message || "After image upload failed");
      setAfterState("error");
    }
  };

  const switchMode = (newMode) => {
    setMode(newMode);
    if (newMode === "single") {
      if (singleInfo) {
        onUploaded({ mode: "single", image_id: singleInfo.image_id, ...singleInfo });
      } else {
        onUploaded(null);
      }
    } else {
      if (beforeInfo && afterInfo) {
        onUploaded({
          mode: "bi_temporal",
          input_type: "BI_TEMPORAL",
          image_ids: [beforeInfo.image_id, afterInfo.image_id],
          beforeInfo,
          afterInfo,
        });
      } else {
        onUploaded(null);
      }
    }
  };

  const resetSingle = () => {
    setSingleState("idle");
    setSingleInfo(null);
    setSingleError(null);
    if (mode === "single") onUploaded(null);
  };

  const resetBefore = () => {
    setBeforeState("idle");
    setBeforeInfo(null);
    setBeforeError(null);
    if (mode === "bi_temporal") onUploaded(null);
  };

  const resetAfter = () => {
    setAfterState("idle");
    setAfterInfo(null);
    setAfterError(null);
    if (mode === "bi_temporal") onUploaded(null);
  };

  return (
    <div className="card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <div className="card-title" style={{ marginBottom: "0.5rem" }}>
        <span>🖼️</span> Image Source
      </div>

      {/* ── Mode Selector Tabs ─────────────────────────────────── */}
      <div style={{
        display: "flex",
        background: "var(--bg-elevated)",
        padding: "4px",
        borderRadius: "var(--radius-md)",
        gap: "4px",
      }}>
        <button
          id="mode-single-btn"
          type="button"
          onClick={() => switchMode("single")}
          style={{
            flex: 1,
            padding: "0.45rem 0.75rem",
            fontSize: "0.78rem",
            fontWeight: 600,
            borderRadius: "var(--radius-sm)",
            border: "none",
            cursor: "pointer",
            background: mode === "single" ? "var(--accent-primary)" : "transparent",
            color: mode === "single" ? "#fff" : "var(--text-secondary)",
            transition: "all 0.2s ease",
          }}
        >
          🖼️ Single Image
        </button>
        <button
          id="mode-bitemporal-btn"
          type="button"
          onClick={() => switchMode("bi_temporal")}
          style={{
            flex: 1,
            padding: "0.45rem 0.75rem",
            fontSize: "0.78rem",
            fontWeight: 600,
            borderRadius: "var(--radius-sm)",
            border: "none",
            cursor: "pointer",
            background: mode === "bi_temporal" ? "var(--accent-secondary)" : "transparent",
            color: mode === "bi_temporal" ? "#fff" : "var(--text-secondary)",
            transition: "all 0.2s ease",
          }}
        >
          🛰️ Bi-Temporal Pair (Change Detection)
        </button>
      </div>

      {/* ── SINGLE IMAGE MODE ──────────────────────────────────── */}
      {mode === "single" && (
        <>
          {singleState === "uploaded" && singleInfo ? (
            <>
              <div className="image-preview-container">
                <img
                  id="uploaded-image-preview"
                  src={imageUrl(singleInfo.image_id)}
                  alt="Uploaded satellite image"
                  className="image-preview"
                />
                <div className="image-preview-overlay">
                  <span className="preview-badge">✓ Uploaded</span>
                  <span style={{ fontSize: "0.73rem", opacity: 0.7 }}>
                    {(singleInfo.size_bytes / 1024).toFixed(1)} KB
                  </span>
                </div>
              </div>
              <button id="replace-image-btn" className="image-replace-btn" onClick={resetSingle}>
                ↺ Replace image
              </button>
            </>
          ) : singleState === "uploading" ? (
            <div style={{ textAlign: "center", padding: "1.5rem 0" }}>
              <div style={{ fontSize: "0.85rem", color: "var(--text-secondary)", marginBottom: "0.5rem" }}>
                Uploading image…
              </div>
              <div className="upload-progress-bar"><div className="upload-progress-fill" /></div>
            </div>
          ) : (
            <div
              id="upload-drop-zone"
              className="upload-zone"
              onClick={() => singleInputRef.current?.click()}
              role="button"
              tabIndex={0}
            >
              <span className="upload-icon" aria-hidden="true">🛰️</span>
              <div className="upload-text-primary">Drop satellite image here</div>
              <div className="upload-text-secondary">or <span className="upload-link">browse files</span></div>
            </div>
          )}
          {singleError && <div className="error-banner" role="alert">⚠️ {singleError}</div>}
          <input
            ref={singleInputRef}
            type="file"
            accept="image/*"
            className="sr-only"
            onChange={(e) => { e.target.files?.[0] && handleSingleUpload(e.target.files[0]); e.target.value = ""; }}
          />
        </>
      )}

      {/* ── BI-TEMPORAL PAIR MODE ────────────────────────────────── */}
      {mode === "bi_temporal" && (
        <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
          <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
            Upload two optical satellite images of the same location acquired at different dates:
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.75rem" }}>
            {/* Slot 1: BEFORE Image */}
            <div style={{
              background: "var(--bg-elevated)",
              border: "1px solid var(--border-subtle)",
              borderRadius: "var(--radius-md)",
              padding: "0.75rem",
              display: "flex",
              flexDirection: "column",
              gap: "0.5rem",
            }}>
              <div style={{ fontSize: "0.78rem", fontWeight: 600, color: "var(--accent-glow)" }}>
                📅 T1 (Before Image)
              </div>

              {beforeState === "uploaded" && beforeInfo ? (
                <>
                  <img
                    src={imageUrl(beforeInfo.image_id)}
                    alt="T1 Before"
                    style={{ width: "100%", height: "110px", objectFit: "cover", borderRadius: "var(--radius-sm)" }}
                  />
                  <span style={{ fontSize: "0.7rem", color: "var(--text-muted)", truncate: true }}>
                    {beforeInfo.filename}
                  </span>
                  <button
                    type="button"
                    onClick={resetBefore}
                    style={{
                      background: "transparent",
                      border: "1px solid var(--border-subtle)",
                      color: "var(--text-secondary)",
                      fontSize: "0.7rem",
                      padding: "0.25rem 0.5rem",
                      borderRadius: "var(--radius-sm)",
                      cursor: "pointer",
                    }}
                  >
                    ↺ Replace
                  </button>
                </>
              ) : beforeState === "uploading" ? (
                <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", padding: "1.5rem 0", textAlign: "center" }}>
                  Uploading T1…
                </div>
              ) : (
                <div
                  onClick={() => beforeInputRef.current?.click()}
                  style={{
                    border: "1.5px dashed var(--border-active)",
                    borderRadius: "var(--radius-sm)",
                    padding: "1.25rem 0.5rem",
                    textAlign: "center",
                    cursor: "pointer",
                    background: "rgba(59,130,246,0.03)",
                  }}
                >
                  <span style={{ fontSize: "1.2rem" }}>📤</span>
                  <div style={{ fontSize: "0.72rem", color: "var(--text-secondary)", marginTop: "0.25rem" }}>
                    Select Before Image
                  </div>
                </div>
              )}
              {beforeError && <span style={{ fontSize: "0.68rem", color: "var(--accent-error)" }}>{beforeError}</span>}
              <input
                ref={beforeInputRef}
                type="file"
                accept="image/*"
                className="sr-only"
                onChange={(e) => { e.target.files?.[0] && handleBeforeUpload(e.target.files[0]); e.target.value = ""; }}
              />
            </div>

            {/* Slot 2: AFTER Image */}
            <div style={{
              background: "var(--bg-elevated)",
              border: "1px solid var(--border-subtle)",
              borderRadius: "var(--radius-md)",
              padding: "0.75rem",
              display: "flex",
              flexDirection: "column",
              gap: "0.5rem",
            }}>
              <div style={{ fontSize: "0.78rem", fontWeight: 600, color: "var(--accent-secondary)" }}>
                📅 T2 (After Image)
              </div>

              {afterState === "uploaded" && afterInfo ? (
                <>
                  <img
                    src={imageUrl(afterInfo.image_id)}
                    alt="T2 After"
                    style={{ width: "100%", height: "110px", objectFit: "cover", borderRadius: "var(--radius-sm)" }}
                  />
                  <span style={{ fontSize: "0.7rem", color: "var(--text-muted)", truncate: true }}>
                    {afterInfo.filename}
                  </span>
                  <button
                    type="button"
                    onClick={resetAfter}
                    style={{
                      background: "transparent",
                      border: "1px solid var(--border-subtle)",
                      color: "var(--text-secondary)",
                      fontSize: "0.7rem",
                      padding: "0.25rem 0.5rem",
                      borderRadius: "var(--radius-sm)",
                      cursor: "pointer",
                    }}
                  >
                    ↺ Replace
                  </button>
                </>
              ) : afterState === "uploading" ? (
                <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", padding: "1.5rem 0", textAlign: "center" }}>
                  Uploading T2…
                </div>
              ) : (
                <div
                  onClick={() => afterInputRef.current?.click()}
                  style={{
                    border: "1.5px dashed var(--border-active)",
                    borderRadius: "var(--radius-sm)",
                    padding: "1.25rem 0.5rem",
                    textAlign: "center",
                    cursor: "pointer",
                    background: "rgba(139,92,246,0.03)",
                  }}
                >
                  <span style={{ fontSize: "1.2rem" }}>📤</span>
                  <div style={{ fontSize: "0.72rem", color: "var(--text-secondary)", marginTop: "0.25rem" }}>
                    Select After Image
                  </div>
                </div>
              )}
              {afterError && <span style={{ fontSize: "0.68rem", color: "var(--accent-error)" }}>{afterError}</span>}
              <input
                ref={afterInputRef}
                type="file"
                accept="image/*"
                className="sr-only"
                onChange={(e) => { e.target.files?.[0] && handleAfterUpload(e.target.files[0]); e.target.value = ""; }}
              />
            </div>
          </div>

          {/* Pair Status Banner */}
          <div style={{
            fontSize: "0.72rem",
            padding: "0.4rem 0.75rem",
            borderRadius: "var(--radius-sm)",
            background: (beforeInfo && afterInfo) ? "rgba(16,185,129,0.12)" : "rgba(255,255,255,0.04)",
            border: `1px solid ${(beforeInfo && afterInfo) ? "rgba(16,185,129,0.3)" : "var(--border-subtle)"}`,
            color: (beforeInfo && afterInfo) ? "var(--accent-success)" : "var(--text-muted)",
            display: "flex",
            alignItems: "center",
            gap: "0.5rem",
          }}>
            <span>{(beforeInfo && afterInfo) ? "✓" : "ℹ️"}</span>
            <span>
              {(beforeInfo && afterInfo)
                ? "Bi-temporal pair ready. Ask a change detection question on the right."
                : "Please upload both T1 (Before) and T2 (After) images to proceed."}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
