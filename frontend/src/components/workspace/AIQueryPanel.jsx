import React, { useState, useMemo } from "react";

/** Lightweight markdown renderer — handles headings, bold, hr, and paragraphs. */
function MarkdownRenderer({ text }) {
  const rendered = useMemo(() => {
    if (!text) return [];
    const lines = text.split(/\n/);
    const elements = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (/^### /.test(line)) {
        elements.push(<h4 key={i} style={{ fontWeight: 700, fontSize: '0.85rem', letterSpacing: '0.08em', textTransform: 'uppercase', color: 'var(--color-accent, #7dd3fc)', margin: '0.75rem 0 0.25rem' }}>{line.slice(4)}</h4>);
      } else if (/^## /.test(line)) {
        elements.push(<h3 key={i} style={{ fontWeight: 700, fontSize: '0.9rem', letterSpacing: '0.05em', textTransform: 'uppercase', color: 'var(--color-accent, #7dd3fc)', margin: '0.75rem 0 0.25rem' }}>{line.slice(3)}</h3>);
      } else if (/^# /.test(line)) {
        elements.push(<h2 key={i} style={{ fontWeight: 700, fontSize: '1rem', letterSpacing: '0.04em', textTransform: 'uppercase', color: 'var(--color-accent, #7dd3fc)', margin: '0.75rem 0 0.25rem' }}>{line.slice(2)}</h2>);
      } else if (/^---+$/.test(line.trim())) {
        elements.push(<hr key={i} style={{ border: 'none', borderTop: '1px solid rgba(255,255,255,0.1)', margin: '0.5rem 0' }} />);
      } else if (line.trim() === '') {
        if (i > 0) elements.push(<br key={i} />);
      } else {
        const parts = line.split(/\*\*(.+?)\*\*/g);
        const content = parts.map((part, pi) => pi % 2 === 1 ? <strong key={pi}>{part}</strong> : part);
        elements.push(<p key={i} style={{ margin: '0.15rem 0', lineHeight: 1.6 }}>{content}</p>);
      }
      i++;
    }
    return elements;
  }, [text]);
  return <div className="markdown-answer">{rendered}</div>;
}
import { queryImage, downloadReport } from "../../api/client";
import { useProfile } from "../../context/ProfileContext";
import { actionClient } from "../../api/actionClient";
import ActionReportModal from "./ActionReportModal";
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
  ChevronRight,
  Eye,
  Sliders,
  Maximize2,
  Crosshair,
  ShieldCheck,
  Info
} from "lucide-react";

export default function AIQueryPanel({
  uploadInfo,
  onResult,
  viewerMode = "side_by_side",
  setViewerMode,
  maskOpacity = 0.65,
  setMaskOpacity,
  selectedRegion = null,
  setSelectedRegion,
  activeLayers = { t1: true, t2: true, mask: true, regions: true },
  setActiveLayers,
}) {
  const [query, setQuery] = useState("");
  const [state, setState] = useState("idle");
  const [localResult, setLocalResult] = useState(null);
  const [error, setError] = useState(null);
  const [downloading, setDownloading] = useState(null);
  const [traceExpanded, setTraceExpanded] = useState(false);
  
  const [actionableObservation, setActionableObservation] = useState(null);
  const [showActionModal, setShowActionModal] = useState(false);

  const { profile } = useProfile();
  const [overrideProfile, setOverrideProfile] = useState(null);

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
      const activeProfile = overrideProfile || profile;
      const res = await queryImage(uploadInfo, query.trim(), activeProfile);
      setLocalResult(res);
      onResult(res);
      setState("result");
      
      try {
        const observation = await actionClient.extractActionability(res);
        setActionableObservation(observation);
      } catch (err) {
        console.error("Failed to extract actionability:", err);
      }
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
    "Analyze this region using both the optical and SAR imagery. Explain what each modality reveals and identify any information that becomes clearer when they are considered together.",
    "What features are visible in optical reflectance versus SAR backscatter?",
    "Verify built-up structures and water boundaries across optical and SAR modalities."
  ];

  const defaultSuggestions = isBiTemporal
    ? [
        "What has changed between these two images? Identify the major changes, explain where they occurred, and provide visual evidence.",
        "Detect changes between these two images.",
        "What changed between the two observations?"
      ]
    : [
        "What is the dominant land cover in this scene?",
        "Classify the land use and describe the surface features.",
        "Identify roads and major infrastructure."
      ];

  const suggestions = isCrossModal ? crossModalSuggestions : defaultSuggestions;

  const isCrossModalResult =
    localResult?.query_type === "optical_sar_analysis" ||
    isCrossModal ||
    Boolean(localResult?.metadata?.fused_evidence || localResult?.metadata?.optical_evidence);

  const visEv =
    localResult?.visual_evidence ||
    localResult?.spatial_evidence?.visual_evidence ||
    localResult?.metadata?.visual_evidence;

  const spatialEv = localResult?.spatial_evidence;
  const agreement = localResult?.metadata?.specialist_agreement;
  const executionTrace = localResult?.execution_trace || localResult?.metadata?.execution_trace;
  const isDegraded =
    localResult?.metadata?.execution_status === "degraded" ||
    executionTrace?.execution_status === "degraded";

  const opticalEvidence =
    localResult?.metadata?.optical_evidence ||
    localResult?.metadata?.fused_evidence?.optical_evidence ||
    visEv?.optical_evidence ||
    spatialEv?.optical_evidence;

  const sarEvidence =
    localResult?.metadata?.sar_evidence ||
    localResult?.metadata?.fused_evidence?.sar_evidence ||
    visEv?.sar_evidence ||
    spatialEv?.sar_evidence;

  const changeRegions = visEv?.regions || spatialEv?.regions || [];
  const topPredictions = visEv?.top_predictions || localResult?.classifications || [];
  const changedPct =
    visEv?.changed_pct !== undefined
      ? visEv.changed_pct
      : spatialEv?.changed_pct !== undefined
      ? spatialEv.changed_pct
      : null;

  const changedPixels =
    visEv?.changed_pixels !== undefined
      ? visEv.changed_pixels
      : spatialEv?.changed_pixels !== undefined
      ? spatialEv.changed_pixels
      : null;

  const totalPixels =
    visEv?.total_pixels !== undefined
      ? visEv.total_pixels
      : spatialEv?.total_pixels !== undefined
      ? spatialEv.total_pixels
      : null;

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
            {/* Status Header */}
            <div className="result-header">
              <div className="result-title">
                <CheckCircle2 className="text-success" size={18} />
                <span className="tech-label">
                  {isCrossModalResult ? "CROSS-MODAL ANALYSIS COMPLETE" : "ANALYSIS COMPLETE"}
                </span>
              </div>
              <div className="badge-group">
                {isDegraded && (
                  <span className="badge badge-warning">DEGRADED / FALLBACK</span>
                )}
                <span className="badge badge-tech">
                  {localResult.query_type?.toUpperCase() || "ANALYSIS"}
                </span>
              </div>
            </div>

            {/* Specialist Conflict Banner if specialists disagree */}
            {agreement && agreement.conflict_detected && (
              <div className="specialist-conflict-banner">
                <div className="conflict-banner-header">
                  <AlertTriangle size={16} className="text-warning" />
                  <span className="tech-label text-warning">⚠ SPECIALIST CONFLICT DETECTED</span>
                </div>
                <p className="conflict-summary">
                  {agreement.status_label || "Change detected by authentic spatial model; auxiliary semantic classifier reported no change."}
                </p>
              </div>
            )}

            {/* ── 1. FINAL INTERPRETATION ──────────────────────────────────── */}
            <div className="evidence-section-box">
              <div className="evidence-section-header">
                <span className="section-step-num">1</span>
                <span className="tech-label section-heading">FINAL INTERPRETATION</span>
              </div>
              <div className="result-answer">
                <MarkdownRenderer text={localResult.answer} />
              </div>
            </div>

            {/* ── 2. MODEL EVIDENCE ────────────────────────────────────────── */}
            <div className="evidence-section-box">
              <div className="evidence-section-header">
                <span className="section-step-num">2</span>
                <span className="tech-label section-heading">MODEL EVIDENCE</span>
              </div>
              <div className="model-evidence-body">
                {/* Bi-Temporal Model Evidence */}
                {isBiTemporal && (
                  <div className="model-evidence-grid">
                    <div className="model-ev-item primary-model">
                      <div className="model-ev-name">
                        <strong>ChangeFormerV6</strong>
                        <span className="provenance-tag authentic">AUTHENTIC_DATA_TRAINED</span>
                      </div>
                      <span className="model-ev-detail">
                        Dense pixel-level change detector trained on authentic LEVIR-CD satellite benchmark.
                      </span>
                    </div>

                    {agreement?.semantic_model && (
                      <div className="model-ev-item secondary-model">
                        <div className="model-ev-name">
                          <strong>{agreement.semantic_model.name || "ChangeVQA"}</strong>
                          <span className="provenance-tag synthetic">{agreement.semantic_model.provenance_status || "SYNTHETIC_CHECKPOINT"}</span>
                        </div>
                        <span className="model-ev-detail">
                          Auxiliary semantic classifier with constrained 12-token vocabulary. Treated as secondary evidence.
                        </span>
                      </div>
                    )}
                  </div>
                )}

                {/* Single Image Land-Cover Model Evidence */}
                {spatialEv?.task === "LAND_COVER_CLASSIFICATION" && (
                  <div className="model-ev-single">
                    <div className="model-ev-name">
                      <strong>satquery_rs_resnet18_eurosat</strong>
                      <span className="provenance-tag authentic">AUTHENTIC_DATA_TRAINED</span>
                    </div>
                    <span className="model-ev-detail">
                      ResNet18 adapted on EuroSAT Sentinel-2 10-class satellite imagery benchmark.
                    </span>
                    {spatialEv?.prediction_probability !== undefined && (
                      <div className="prediction-callout">
                        <span className="tech-label">Dominant Class:</span>
                        <span className="pred-class-text">{spatialEv.predicted_class}</span>
                        <span className="pred-prob-badge">
                          {(spatialEv.prediction_probability * 100).toFixed(1)}% prediction probability
                        </span>
                      </div>
                    )}
                  </div>
                )}

                {/* Optical + SAR Model Evidence */}
                {isCrossModalResult && (
                  <div className="model-ev-single">
                    <div className="model-ev-name">
                      <strong>OpticalSARSpecialist-v1</strong>
                      <span className="provenance-tag authentic">AUTHENTIC_DATA_TRAINED</span>
                    </div>
                    <span className="model-ev-detail">
                      Evidence-level dual-branch reasoning over co-registered Optical multispectral reflectance and SAR microwave backscatter.
                    </span>
                  </div>
                )}

                {/* General VQA / Captioning Model Evidence */}
                {!isBiTemporal && spatialEv?.task !== "LAND_COVER_CLASSIFICATION" && !isCrossModalResult && (
                  <div className="model-ev-single">
                    <div className="model-ev-name">
                      <strong>{localResult.metadata?.provider || "Remote-Sensing Vision-Language Model"}</strong>
                      <span className="provenance-tag authentic">VLM_INFERENCE</span>
                    </div>
                    <span className="model-ev-detail">
                      High-resolution visual question answering and qualitative feature reasoning.
                    </span>
                  </div>
                )}
              </div>
            </div>

            {/* ── 3. SPATIAL EVIDENCE ──────────────────────────────────────── */}
            <div className="evidence-section-box">
              <div className="evidence-section-header">
                <span className="section-step-num">3</span>
                <span className="tech-label section-heading">SPATIAL EVIDENCE</span>
              </div>
              <div className="spatial-evidence-body">
                {isBiTemporal && changedPct !== null ? (
                  <div className="spatial-stats-table">
                    <div className="stat-row">
                      <span className="stat-label">Changed pixels</span>
                      <span className="stat-val">
                        {changedPixels !== null ? `${changedPixels.toLocaleString()} px` : "N/A"}
                      </span>
                    </div>
                    <div className="stat-row">
                      <span className="stat-label">Total grid pixels</span>
                      <span className="stat-val">
                        {totalPixels !== null ? `${totalPixels.toLocaleString()} px` : "65,536 px (256×256)"}
                      </span>
                    </div>
                    <div className="stat-row highlight-stat">
                      <span className="stat-label">Changed model area</span>
                      <span className="stat-val highlight">{changedPct.toFixed(2)}%</span>
                    </div>
                    <div className="stat-row">
                      <span className="stat-label">Mask resolution</span>
                      <span className="stat-val">256 × 256</span>
                    </div>
                    <div className="disclaimer-callout">
                      <Info size={13} className="text-secondary" />
                      <span>
                        Real-world area in m²/hectares is unavailable because calibrated GSD/georeferencing metadata was not provided.
                      </span>
                    </div>
                  </div>
                ) : spatialEv?.task === "LAND_COVER_CLASSIFICATION" ? (
                  <div className="spatial-notice-box">
                    <Info size={14} className="text-accent" />
                    <span>
                      Patch-level scene classification evidence only; dense pixel segmentation or bounding boxes are not produced by this model architecture.
                    </span>
                  </div>
                ) : isCrossModalResult ? (
                  <div className="spatial-notice-box">
                    <Info size={14} className="text-accent" />
                    <span>
                      Dual-sensor co-registered observations evaluated jointly. Multimodal reasoning without claiming radiometric pixel-level fusion.
                    </span>
                  </div>
                ) : (
                  <div className="spatial-notice-box">
                    <Info size={14} className="text-secondary" />
                    <span>
                      Spatial grounding unavailable for this result. Bounding boxes are not invented from textual descriptions.
                    </span>
                  </div>
                )}
              </div>
            </div>

            {/* ── 4. VISUAL EVIDENCE ───────────────────────────────────────── */}
            <div className="evidence-section-box">
              <div className="evidence-section-header">
                <span className="section-step-num">4</span>
                <span className="tech-label section-heading">VISUAL EVIDENCE</span>
              </div>
              <div className="visual-evidence-body">
                {/* A. Bi-Temporal Visual Evidence Controls & Connected Components */}
                {isBiTemporal && (
                  <div className="bitemporal-visual-evidence">
                    {/* View mode toggle shortcuts */}
                    <div className="viewer-mode-shortcuts">
                      <span className="tech-label">VIEW MODE:</span>
                      <div className="mode-btn-group">
                        <button
                          className={`mode-btn ${viewerMode === "side_by_side" ? "active" : ""}`}
                          onClick={() => setViewerMode && setViewerMode("side_by_side")}
                        >
                          Original
                        </button>
                        <button
                          className={`mode-btn ${viewerMode === "mask_only" ? "active" : ""}`}
                          onClick={() => setViewerMode && setViewerMode("mask_only")}
                        >
                          Mask Only
                        </button>
                        <button
                          className={`mode-btn ${viewerMode === "overlay" ? "active" : ""}`}
                          onClick={() => setViewerMode && setViewerMode("overlay")}
                        >
                          Mask Overlay
                        </button>
                        <button
                          className={`mode-btn ${viewerMode === "evidence" ? "active" : ""}`}
                          onClick={() => setViewerMode && setViewerMode("evidence")}
                        >
                          Evidence View
                        </button>
                      </div>
                    </div>

                    {/* Mask Opacity Slider */}
                    {setMaskOpacity && (
                      <div className="panel-opacity-slider">
                        <span className="tech-label">MASK OPACITY:</span>
                        <input
                          type="range"
                          min="0.1"
                          max="1.0"
                          step="0.05"
                          value={maskOpacity}
                          onChange={(e) => setMaskOpacity(parseFloat(e.target.value))}
                          className="viewer-range-slider"
                        />
                        <span className="tech-label">{Math.round(maskOpacity * 100)}%</span>
                      </div>
                    )}

                    {/* Detected Connected Component Change Regions */}
                    <div className="detected-regions-section">
                      <span className="tech-label regions-header">
                        DETECTED CHANGE REGIONS ({changeRegions.length}):
                      </span>
                      {changeRegions.length > 0 ? (
                        <div className="regions-cards-list">
                          {changeRegions.map((reg) => {
                            const isSelected = selectedRegion && (selectedRegion.rank === reg.rank || selectedRegion.region_id === reg.region_id);
                            return (
                              <div
                                key={reg.rank || reg.region_id}
                                className={`region-card ${isSelected ? "selected" : ""}`}
                              >
                                <div className="region-card-info">
                                  <span className="region-title">
                                    #{reg.rank || reg.region_id} {reg.name || "Change Region"}
                                  </span>
                                  <span className="region-meta">
                                    {reg.area_pixels?.toLocaleString()} px ({reg.contribution_pct}% contribution)
                                  </span>
                                  {reg.bbox && (
                                    <span className="region-bbox-tag">
                                      BBox: [{reg.bbox.join(", ")}]
                                    </span>
                                  )}
                                </div>
                                <button
                                  className={`btn-view-evidence ${isSelected ? "active" : ""}`}
                                  onClick={() => {
                                    if (setSelectedRegion) setSelectedRegion(reg);
                                    if (setViewerMode) setViewerMode("evidence");
                                    if (setActiveLayers && activeLayers) {
                                      setActiveLayers({ ...activeLayers, mask: true, regions: true, t2: true });
                                    }
                                  }}
                                  title="Focus viewer on this region"
                                >
                                  <Eye size={12} />
                                  <span>{isSelected ? "Focused" : "View Region"}</span>
                                </button>
                              </div>
                            );
                          })}
                        </div>
                      ) : (
                        <p className="no-regions-text">
                          No significant connected component change regions extracted.
                        </p>
                      )}
                    </div>
                  </div>
                )}

                {/* B. Land Cover Top-k Predictions Probabilities */}
                {topPredictions.length > 0 && spatialEv?.task === "LAND_COVER_CLASSIFICATION" && (
                  <div className="landcover-probabilities-card">
                    <span className="tech-label prob-card-header">
                      CLASS PREDICTION PROBABILITIES:
                    </span>
                    <div className="prob-bars-list">
                      {topPredictions.slice(0, 5).map((pred, pIdx) => {
                        const probPct = (pred.prediction_probability * 100).toFixed(1);
                        return (
                          <div key={pIdx} className="prob-bar-item">
                            <div className="prob-bar-label">
                              <span className="class-name">{pred.class}</span>
                              <span className="class-pct">{probPct}%</span>
                            </div>
                            <div className="progress-bar-track">
                              <div
                                className="progress-bar-fill"
                                style={{ width: `${probPct}%` }}
                              ></div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* C. Optical + SAR Modality Breakdown */}
                {isCrossModalResult && (
                  <div className="crossmodal-evidence-panel">
                    <div className="modality-ev-grid">
                      <div className="modality-ev-col optical-col">
                        <div className="col-header">
                          <Layers size={13} className="text-accent" />
                          <span className="tech-label">OPTICAL OBSERVATION</span>
                        </div>
                        {opticalEvidence ? (
                          <div className="ev-details">
                            <div className="detail-line">
                              <span className="tech-label">Dimensions:</span>
                              <span>{opticalEvidence.dimensions || "N/A"}</span>
                            </div>
                            <div className="detail-line">
                              <span className="tech-label">Bands:</span>
                              <span>{opticalEvidence.bands || 3} (RGB Visible)</span>
                            </div>
                            <div className="detail-line">
                              <span className="tech-label">CRS:</span>
                              <span>{opticalEvidence.crs || "Uncalibrated"}</span>
                            </div>
                            <div className="detail-tags">
                              <span className="mini-tag">Visible ground colors</span>
                              <span className="mini-tag">Spectral reflectance</span>
                            </div>
                          </div>
                        ) : (
                          <p className="no-ev">Optical metadata not provided.</p>
                        )}
                      </div>

                      <div className="modality-ev-col sar-col">
                        <div className="col-header">
                          <Radio size={13} className="text-accent" />
                          <span className="tech-label">SAR RADAR BACKSCATTER</span>
                        </div>
                        {sarEvidence ? (
                          <div className="ev-details">
                            <div className="detail-line">
                              <span className="tech-label">Dimensions:</span>
                              <span>{sarEvidence.dimensions || "N/A"}</span>
                            </div>
                            <div className="detail-line">
                              <span className="tech-label">Bands:</span>
                              <span>{sarEvidence.bands || 1} (Microwave)</span>
                            </div>
                            <div className="detail-line">
                              <span className="tech-label">CRS:</span>
                              <span>{sarEvidence.crs || "Uncalibrated"}</span>
                            </div>
                            <div className="detail-tags">
                              <span className="mini-tag">Microwave backscatter</span>
                              <span className="mini-tag">Structural double-bounce</span>
                            </div>
                          </div>
                        ) : (
                          <p className="no-ev">SAR metadata not provided.</p>
                        )}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* ── 5. SPECIALIST AGREEMENT & RESOLUTION ─────────────────────── */}
            <div className="evidence-section-box">
              <div className="evidence-section-header">
                <span className="section-step-num">5</span>
                <span className="tech-label section-heading">SPECIALIST AGREEMENT & RESOLUTION</span>
              </div>
              <div className="agreement-body">
                {agreement ? (
                  <div className={`agreement-card ${agreement.conflict_detected ? "has-conflict" : "concordant"}`}>
                    <div className="agreement-title-row">
                      {agreement.conflict_detected ? (
                        <AlertTriangle size={16} className="text-warning" />
                      ) : (
                        <CheckCircle2 size={16} className="text-success" />
                      )}
                      <strong>
                        {agreement.status_label || (agreement.conflict_detected ? "SPECIALIST CONFLICT" : "CONCORDANT EVALUATION")}
                      </strong>
                    </div>

                    {agreement.conflict_detected && (
                      <div className="conflict-specialist-breakdown">
                        <div className="specialist-side spatial-side">
                          <span className="tech-label">PRIMARY (SPATIAL):</span>
                          <span>ChangeFormerV6 → Spatial change detected ({changedPct?.toFixed(2)}% of grid)</span>
                          <span className="prov-note">LEVIR-CD Authenticated Dense Change Mask</span>
                        </div>
                        <div className="specialist-side semantic-side">
                          <span className="tech-label">AUXILIARY (SEMANTIC):</span>
                          <span>ChangeVQA → "{agreement.semantic_model?.raw_answer || "no change"}"</span>
                          <span className="prov-note">Synthetic EuroSAT Checkpoint (12-token vocab)</span>
                        </div>
                      </div>
                    )}

                    <div className="resolution-rationale-box">
                      <span className="tech-label rationale-label">EVIDENCE RESOLUTION:</span>
                      <p>
                        {agreement.rationale || (
                          agreement.conflict_detected
                            ? "Spatial evidence is prioritized because ChangeFormer provides authenticated dense spatial change detection on empirical satellite benchmarks."
                            : "Both specialists concordantly evaluated the remote-sensing scene."
                        )}
                      </p>
                    </div>
                  </div>
                ) : (
                  <div className="single-specialist-agreement">
                    <CheckCircle2 size={15} className="text-success" />
                    <span>Single specialist executed and validated with authentic remote-sensing provenance.</span>
                  </div>
                )}
              </div>
            </div>

            {/* ── 6. AUDITABLE EXECUTION TRACE ────────────────────────────── */}
            {executionTrace && (
              <div className="trace-section">
                <button
                  className="trace-toggle-btn"
                  onClick={() => setTraceExpanded(!traceExpanded)}
                  type="button"
                >
                  <Cpu size={14} className="text-accent" />
                  <span className="tech-label">EXECUTION TRACE (ISRO AUDIT)</span>
                  {traceExpanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                  {executionTrace.total_duration_ms !== undefined && (
                    <span className="trace-total-ms tech-label">
                      {executionTrace.total_duration_ms.toFixed(1)} ms
                    </span>
                  )}
                </button>

                {traceExpanded && (
                  <div className="trace-timeline">
                    <div className="trace-steps-list">
                      {(executionTrace.steps || []).map((step, idx) => (
                        <div key={idx} className={`trace-step-item status-${step.status || "completed"}`}>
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
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ── ACTION REPORT BANNER ───────────────────────────────────── */}
            {actionableObservation && (
              <div className="action-report-banner bg-red-900/30 border border-red-500 rounded p-4 mb-4 flex items-center justify-between">
                <div>
                  <h4 className="text-red-400 font-bold flex items-center gap-2">
                    <AlertTriangle size={16} /> ACTIONABLE ANOMALY DETECTED
                  </h4>
                  <p className="text-sm text-gray-300 mt-1">
                    {actionableObservation.title} - This observation meets the threshold for an official action report.
                  </p>
                </div>
                <button 
                  onClick={() => setShowActionModal(true)}
                  className="px-4 py-2 bg-red-600 hover:bg-red-700 text-white rounded text-sm font-bold flex items-center gap-2 whitespace-nowrap"
                >
                  <FileText size={16} />
                  Generate Action Report
                </button>
              </div>
            )}

            {/* ── 7. AUDIT REPORT DOWNLOADS ────────────────────────────────── */}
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
                title="Download formatted ISRO audit PDF report"
              >
                <FileText size={14} />
                {downloading === "pdf" ? "Generating PDF..." : "Download PDF Report"}
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Query Input Bar */}
      <div className="query-input-section">
        {profile && (
          <div className="flex items-center justify-between mb-2 text-xs">
            <span className="text-slate-400">Explanation:</span>
            <select
              className="bg-slate-800 border border-slate-700 text-slate-300 rounded px-2 py-1"
              value={overrideProfile ? overrideProfile.preferred_detail : profile.preferred_detail}
              onChange={(e) => {
                const newDetail = e.target.value;
                if (newDetail === profile.preferred_detail) {
                  setOverrideProfile(null);
                } else {
                  setOverrideProfile({ ...profile, preferred_detail: newDetail });
                }
              }}
            >
              <option value="simple">Simple</option>
              <option value="balanced">Balanced</option>
              <option value="technical">Technical</option>
            </select>
          </div>
        )}
        <form className="query-form" onSubmit={handleSubmit}>
          <input
            id="query-input-field"
            type="text"
            className="query-input"
            placeholder={
              isCrossModal
                ? "Ask about optical vs SAR features, structures, water bodies..."
                : isBiTemporal
                ? "Ask what changed between T1 and T2..."
                : "Ask about land cover, infrastructure, spectral features..."
            }
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            disabled={state === "analyzing"}
          />
          <button
            id="query-submit-btn"
            type="submit"
            className="query-submit"
            disabled={state === "analyzing" || !query.trim()}
            aria-label="Send query"
          >
            <Send size={16} />
          </button>
        </form>
      </div>

      {showActionModal && actionableObservation && (
        <ActionReportModal 
          observation={actionableObservation}
          onClose={() => setShowActionModal(false)}
          onSent={(result) => {
            setShowActionModal(false);
            console.log("Report sent successfully:", result);
          }}
        />
      )}
    </div>
  );
}
