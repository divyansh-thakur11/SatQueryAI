import { useRef, useEffect } from "react";

export default function TechnicalStrip({ uploadInfo, result }) {
  const isImageReady = Boolean(uploadInfo);
  const trace = result?.execution_trace || result?.metadata?.execution_trace;

  // Real execution latency from backend ExecutionTrace
  const latencyDisplay =
    trace?.total_duration_ms !== undefined && trace?.total_duration_ms !== null
      ? `${Number(trace.total_duration_ms).toFixed(1)} ms`
      : "--";

  // Honest confidence representation (never fabricated)
  let confidenceDisplay = "--";
  if (result) {
    if (result.confidence !== null && result.confidence !== undefined) {
      confidenceDisplay = `${(result.confidence * 100).toFixed(1)}%`;
    } else {
      confidenceDisplay = "UNCALIBRATED";
    }
  }

  // Real executed model(s)
  let modelName = "--";
  if (trace?.selected_specialists?.length > 0) {
    modelName = trace.selected_specialists.join(" + ");
  } else if (result?.metadata?.model_info?.name) {
    modelName = result.metadata.model_info.name;
    if (result.metadata.model_info.version) modelName += ` (${result.metadata.model_info.version})`;
  } else if (result?.metadata?.provider) {
    modelName = result.metadata.provider;
  }

  // Real image dimensions & band count from backend upload response
  let dimensions = "--";
  if (uploadInfo) {
    if (uploadInfo.mode === "single" && uploadInfo.width && uploadInfo.height) {
      dimensions = `${uploadInfo.width} × ${uploadInfo.height}${uploadInfo.band_count ? ` (${uploadInfo.band_count}B)` : ""}`;
    } else if (uploadInfo.mode === "bi_temporal") {
      const b = uploadInfo.beforeInfo;
      const a = uploadInfo.afterInfo;
      if (b?.width && b?.height) {
        dimensions = `T1/T2: ${b.width} × ${b.height}${b.band_count ? ` (${b.band_count}B)` : ""}`;
      } else if (a?.width && a?.height) {
        dimensions = `T2: ${a.width} × ${a.height}`;
      }
    } else if (uploadInfo.mode === "cross_modal") {
      const opt = uploadInfo.opticalInfo;
      const sar = uploadInfo.sarInfo;
      if (opt?.width && sar?.width) {
        dimensions = `Opt ${opt.width}×${opt.height} | SAR ${sar.width}×${sar.height}`;
      } else if (opt?.width) {
        dimensions = `Opt: ${opt.width} × ${opt.height}`;
      } else if (sar?.width) {
        dimensions = `SAR: ${sar.width} × ${sar.height}`;
      }
    }
  }

  // Real CRS / Geospatial Reference (never fabricated coordinates)
  const crsValue =
    uploadInfo?.crs ||
    uploadInfo?.beforeInfo?.crs ||
    uploadInfo?.opticalInfo?.crs ||
    uploadInfo?.sarInfo?.crs ||
    result?.spatial_evidence?.crs ||
    (isImageReady ? "Uncalibrated" : "--");

  return (
    <div className="technical-strip">
      <div className="tech-stat">
        <span className="tech-label">SPECIALIST(S)</span>
        <span className="tech-value">{modelName}</span>
      </div>
      <div className="tech-stat">
        <span className="tech-label">PIPELINE</span>
        <span className="tech-value status-active">
          {trace?.execution_status ? trace.execution_status.toUpperCase() : isImageReady ? "READY" : "STANDBY"}
        </span>
      </div>
      <div className="tech-stat">
        <span className="tech-label">LATENCY</span>
        <span className="tech-value">{latencyDisplay}</span>
      </div>
      <div className="tech-stat">
        <span className="tech-label">RASTER GRID</span>
        <span className="tech-value">{dimensions}</span>
      </div>
      <div className="tech-stat">
        <span className="tech-label">CONFIDENCE</span>
        <span className="tech-value">{confidenceDisplay}</span>
      </div>
      <div className="tech-stat">
        <span className="tech-label">CRS</span>
        <span className="tech-value">{crsValue}</span>
      </div>
    </div>
  );
}
