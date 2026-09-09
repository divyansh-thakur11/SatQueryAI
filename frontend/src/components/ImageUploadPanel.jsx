/**
 * ImageUploadPanel.jsx — Left panel: drag-and-drop upload + image preview.
 *
 * States handled: idle, uploading, uploaded, error
 */
import { useCallback, useRef, useState } from "react";
import { uploadImage, imageUrl } from "../api/client";

/**
 * @param {{
 *   onUploaded: (info: {image_id: string, filename: string, url: string}) => void
 * }} props
 */
export default function ImageUploadPanel({ onUploaded }) {
  const [state, setState] = useState("idle"); // idle | uploading | uploaded | error
  const [uploadInfo, setUploadInfo] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState(null);

  const fileInputRef = useRef(null);

  const handleFile = useCallback(
    async (file) => {
      if (!file) return;
      setError(null);
      setState("uploading");

      try {
        const info = await uploadImage(file);
        setUploadInfo(info);
        setState("uploaded");
        onUploaded(info);
      } catch (err) {
        setError(err.message || "Upload failed");
        setState("error");
      }
    },
    [onUploaded]
  );

  // ── Drag-and-drop handlers ─────────────────────────────────────
  const onDragOver = (e) => { e.preventDefault(); setDragOver(true); };
  const onDragLeave = () => setDragOver(false);
  const onDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  };

  // ── Click-to-browse ────────────────────────────────────────────
  const onInputChange = (e) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
    // Reset input so the same file can be re-selected
    e.target.value = "";
  };

  const triggerBrowse = () => fileInputRef.current?.click();

  const resetUpload = () => {
    setState("idle");
    setUploadInfo(null);
    setError(null);
    onUploaded(null);
  };

  return (
    <div className="card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <div className="card-title">
        <span>🖼️</span> Image Source
      </div>

      {/* ── Uploaded preview ──────────────────────────────────── */}
      {state === "uploaded" && uploadInfo && (
        <>
          <div className="image-preview-container">
            <img
              id="uploaded-image-preview"
              src={imageUrl(uploadInfo.image_id)}
              alt="Uploaded satellite image preview"
              className="image-preview"
            />
            <div className="image-preview-overlay">
              <span className="preview-badge">✓ Uploaded</span>
              <span style={{ fontSize: "0.73rem", opacity: 0.7 }}>
                {(uploadInfo.size_bytes / 1024).toFixed(1)} KB
              </span>
            </div>
          </div>

          <button
            id="replace-image-btn"
            className="image-replace-btn"
            onClick={resetUpload}
          >
            ↺ Replace image
          </button>
        </>
      )}

      {/* ── Upload zone (idle / error) ─────────────────────────── */}
      {(state === "idle" || state === "error") && (
        <>
          <div
            id="upload-drop-zone"
            className={`upload-zone${dragOver ? " drag-over" : ""}`}
            onDragOver={onDragOver}
            onDragLeave={onDragLeave}
            onDrop={onDrop}
            onClick={triggerBrowse}
            role="button"
            tabIndex={0}
            aria-label="Upload satellite image"
            onKeyDown={(e) => e.key === "Enter" && triggerBrowse()}
          >
            <span className="upload-icon" aria-hidden="true">🛰️</span>
            <div className="upload-text-primary">
              Drop a satellite image here
            </div>
            <div className="upload-text-secondary">
              or{" "}
              <span className="upload-link" onClick={(e) => { e.stopPropagation(); triggerBrowse(); }}>
                browse files
              </span>
              {" "}· JPEG, PNG, TIFF, WebP
            </div>
          </div>

          {error && (
            <div className="error-banner" role="alert">
              <span aria-hidden="true">⚠️</span>
              <span>{error}</span>
            </div>
          )}
        </>
      )}

      {/* ── Uploading progress ─────────────────────────────────── */}
      {state === "uploading" && (
        <div style={{ textAlign: "center", padding: "1.5rem 0" }}>
          <div style={{ fontSize: "0.88rem", color: "var(--text-secondary)", marginBottom: "0.5rem" }}>
            Uploading image…
          </div>
          <div className="upload-progress-bar">
            <div className="upload-progress-fill" />
          </div>
        </div>
      )}

      {/* ── Hidden file input ──────────────────────────────────── */}
      <input
        ref={fileInputRef}
        type="file"
        id="file-input"
        accept="image/jpeg,image/png,image/webp,image/tiff,image/bmp"
        className="sr-only"
        aria-label="File upload input"
        onChange={onInputChange}
      />

      {/* ── Image info (after upload) ──────────────────────────── */}
      {state === "uploaded" && uploadInfo && (
        <div style={{
          background: "var(--bg-elevated)",
          borderRadius: "var(--radius-sm)",
          padding: "0.6rem 0.85rem",
          fontSize: "0.75rem",
          color: "var(--text-muted)",
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: "0.25rem 1rem",
        }}>
          <span>ID: <strong style={{ color: "var(--text-secondary)" }}>{uploadInfo.image_id}</strong></span>
          <span>Type: <strong style={{ color: "var(--text-secondary)" }}>{uploadInfo.content_type?.split("/")[1] || "—"}</strong></span>
          <span style={{ gridColumn: "1/-1" }}>
            File: <strong style={{ color: "var(--text-secondary)" }}>{uploadInfo.filename}</strong>
          </span>
        </div>
      )}
    </div>
  );
}
