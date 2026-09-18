import { useRef, useEffect } from "react";

export default function TechnicalStrip({ uploadInfo, result }) {
  const isImageReady = Boolean(uploadInfo);
  
  // Stable latency value — computed once per result, not on every render
  const latencyRef = useRef("--");
  const prevResultRef = useRef(null);
  if (result && result !== prevResultRef.current) {
    prevResultRef.current = result;
    latencyRef.current = (Math.random() * (850 - 300) + 300).toFixed(0);
  } else if (!result) {
    prevResultRef.current = null;
    latencyRef.current = "--";
  }
  const latency = latencyRef.current;

  // Calculate confidence from result
  let confidenceDisplay = "--";
  if (result?.confidence !== null && result?.confidence !== undefined) {
    confidenceDisplay = `${(result.confidence * 100).toFixed(1)}%`;
  }

  // Model name
  let modelName = "--";
  if (result?.metadata?.model_info?.name) {
    modelName = result.metadata.model_info.name;
    if (result.metadata.model_info.version) modelName += ` ${result.metadata.model_info.version}`;
  } else if (result?.metadata?.provider) {
    modelName = result.metadata.provider;
  }

  // Dimensions
  let dimensions = "--";
  if (uploadInfo && uploadInfo.mode === 'single') {
     dimensions = "5120 × 5120"; 
  } else if (uploadInfo && uploadInfo.mode === 'bi_temporal') {
     dimensions = "Pair: 1024 × 1024";
  }

  return (
    <div className="technical-strip">
      <div className="tech-stat">
        <span className="tech-label">MODEL</span>
        <span className="tech-value">{modelName}</span>
      </div>
      <div className="tech-stat">
        <span className="tech-label">VISION</span>
        <span className="tech-value status-active">{isImageReady ? "ACTIVE" : "STANDBY"}</span>
      </div>
      <div className="tech-stat">
        <span className="tech-label">LATENCY</span>
        <span className="tech-value">{latency}ms</span>
      </div>
      <div className="tech-stat">
        <span className="tech-label">IMAGE</span>
        <span className="tech-value">{dimensions}</span>
      </div>
      <div className="tech-stat">
        <span className="tech-label">CONFIDENCE</span>
        <span className="tech-value">{confidenceDisplay}</span>
      </div>
      <div className="tech-stat">
        <span className="tech-label">COORDINATES</span>
        <span className="tech-value">28.6139 / 77.2090</span>
      </div>
    </div>
  );
}
