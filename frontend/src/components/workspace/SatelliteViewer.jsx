import React, { useState } from 'react';
import {
  Satellite,
  ZoomIn,
  ZoomOut,
  Maximize,
  Layers,
  MapPin,
  Sliders,
  Eye,
  CheckSquare,
  Square,
  Crosshair,
  AlertCircle
} from 'lucide-react';
import { imageUrl, outputUrl } from '../../api/client';

export default function SatelliteViewer({
  uploadInfo,
  analysisResult,
  viewerMode = 'side_by_side',
  setViewerMode,
  maskOpacity = 0.65,
  setMaskOpacity,
  activeLayers = { t1: true, t2: true, mask: true, regions: true },
  setActiveLayers,
  selectedRegion = null,
  setSelectedRegion,
}) {
  // Local state fallbacks if not passed from parent
  const [internalMode, setInternalMode] = useState('side_by_side');
  const [internalOpacity, setInternalOpacity] = useState(0.65);
  const [internalLayers, setInternalLayers] = useState({ t1: true, t2: true, mask: true, regions: true });
  const [showLayerMenu, setShowLayerMenu] = useState(false);
  const [zoomLevel, setZoomLevel] = useState(1);

  const mode = setViewerMode ? viewerMode : internalMode;
  const changeMode = setViewerMode || setInternalMode;

  const opacity = setMaskOpacity ? maskOpacity : internalOpacity;
  const changeOpacity = setMaskOpacity || setInternalOpacity;

  const layers = setActiveLayers ? activeLayers : internalLayers;
  const changeLayers = setActiveLayers || setInternalLayers;

  const toggleLayer = (key) => {
    changeLayers({ ...layers, [key]: !layers[key] });
  };

  const isReady = Boolean(uploadInfo);
  if (!isReady) {
    return (
      <div className="viewer-panel glass-panel empty-viewer">
        <div className="viewer-empty-content">
          <Satellite size={48} className="empty-icon" />
          <h3>SATELLITE VIEWER</h3>
          <p className="tech-label">Upload imagery to initialize the analysis environment.</p>
        </div>
      </div>
    );
  }

  const isCrossModal = uploadInfo.mode === 'cross_modal';
  const isBiTemporal = uploadInfo.mode === 'bi_temporal';

  // Extract visual evidence metadata
  const visEv =
    analysisResult?.visual_evidence ||
    analysisResult?.spatial_evidence?.visual_evidence ||
    analysisResult?.metadata?.visual_evidence;

  const spatialEv = analysisResult?.spatial_evidence;
  const masks = analysisResult?.metadata?.masks || [];
  const maskPathOrUrl =
    visEv?.mask_url ||
    visEv?.mask_filename ||
    (masks[0] ? (masks[0].url || masks[0].path) : null);

  const maskSrc = maskPathOrUrl ? outputUrl(maskPathOrUrl) : null;
  const regions = visEv?.regions || spatialEv?.regions || [];
  const modelGrid = visEv?.width || 256;

  // Single-image bounding boxes (if model provides spatial grounding)
  const singleBBoxes = analysisResult?.bounding_boxes || visEv?.bounding_boxes || [];

  // Authentic telemetry extraction (NO FABRICATION)
  const crsDisplay =
    spatialEv?.crs ||
    uploadInfo?.crs ||
    uploadInfo?.opticalInfo?.crs ||
    uploadInfo?.sarInfo?.crs ||
    'Uncalibrated';

  const bounds = spatialEv?.bounds || uploadInfo?.bounds;
  const gsdDisplay = spatialEv?.gsd || uploadInfo?.gsd ? `GSD: ${spatialEv?.gsd || uploadInfo?.gsd}` : 'GSD: Not Provided';

  const changedPct =
    visEv?.changed_pct !== undefined
      ? visEv.changed_pct
      : spatialEv?.changed_pct !== undefined
      ? spatialEv.changed_pct
      : null;

  return (
    <div className="viewer-panel glass-panel">
      {/* Top Toolbar */}
      <div className="viewer-toolbar">
        {/* Zoom and fullscreen controls */}
        <div className="toolbar-group">
          <button
            className="toolbar-btn"
            onClick={() => setZoomLevel((z) => Math.min(2.5, +(z + 0.25).toFixed(2)))}
            title="Zoom In"
          >
            <ZoomIn size={15} />
          </button>
          <button
            className="toolbar-btn"
            onClick={() => setZoomLevel((z) => Math.max(1, +(z - 0.25).toFixed(2)))}
            title="Zoom Out"
          >
            <ZoomOut size={15} />
          </button>
          <button
            className="toolbar-btn"
            onClick={() => setZoomLevel(1)}
            title="Reset Zoom"
          >
            <Maximize size={15} />
          </button>
        </div>

        {/* Bi-Temporal View Mode Selector */}
        {isBiTemporal && (
          <div className="toolbar-group viewer-modes-group">
            <button
              className={`mode-tab-btn ${mode === 'side_by_side' ? 'active' : ''}`}
              onClick={() => changeMode('side_by_side')}
              title="Side-by-Side: Original T1 and T2 comparison"
            >
              Side-by-Side
            </button>
            <button
              className={`mode-tab-btn ${mode === 'overlay' ? 'active' : ''}`}
              onClick={() => changeMode('overlay')}
              disabled={!maskSrc}
              title={maskSrc ? "Mask Overlay: ChangeFormer mask on T2" : "Mask not yet available"}
            >
              Mask Overlay
            </button>
            <button
              className={`mode-tab-btn ${mode === 'mask_only' ? 'active' : ''}`}
              onClick={() => changeMode('mask_only')}
              disabled={!maskSrc}
              title={maskSrc ? "Mask Only: ChangeFormer binary change mask" : "Mask not yet available"}
            >
              Mask Only
            </button>
            <button
              className={`mode-tab-btn ${mode === 'evidence' ? 'active' : ''}`}
              onClick={() => changeMode('evidence')}
              title="Evidence View: T1, T2 and detected change regions"
            >
              Evidence View
            </button>
          </div>
        )}

        {/* Layers & Opacity Menu */}
        <div className="toolbar-group toolbar-right-group">
          {isBiTemporal && maskSrc && (mode === 'overlay' || mode === 'evidence') && (
            <div className="opacity-slider-control" title="Adjust change mask opacity">
              <Sliders size={13} className="text-secondary" />
              <span className="tech-label slider-label">{Math.round(opacity * 100)}%</span>
              <input
                type="range"
                min="0.1"
                max="1.0"
                step="0.05"
                value={opacity}
                onChange={(e) => changeOpacity(parseFloat(e.target.value))}
                className="viewer-range-slider"
              />
            </div>
          )}

          <div className="layer-menu-wrapper">
            <button
              className={`toolbar-btn ${showLayerMenu ? 'active' : ''}`}
              onClick={() => setShowLayerMenu(!showLayerMenu)}
              title="Toggle Imagery and Evidence Layers"
            >
              <Layers size={15} />
              <span className="tech-label">LAYERS</span>
            </button>

            {showLayerMenu && (
              <div className="layer-dropdown-panel glass-panel">
                <div className="layer-dropdown-header">
                  <span className="tech-label">LAYER VISIBILITY</span>
                </div>
                {isBiTemporal ? (
                  <div className="layer-options-list">
                    <label className="layer-checkbox-item">
                      <input
                        type="checkbox"
                        checked={layers.t1}
                        onChange={() => toggleLayer('t1')}
                      />
                      <span>T1 — Before (Image A)</span>
                    </label>
                    <label className="layer-checkbox-item">
                      <input
                        type="checkbox"
                        checked={layers.t2}
                        onChange={() => toggleLayer('t2')}
                      />
                      <span>T2 — After (Image B)</span>
                    </label>
                    <label className="layer-checkbox-item">
                      <input
                        type="checkbox"
                        checked={layers.mask}
                        disabled={!maskSrc}
                        onChange={() => toggleLayer('mask')}
                      />
                      <span>Change Mask {maskSrc ? '(ChangeFormer)' : '(Unavailable)'}</span>
                    </label>
                    <label className="layer-checkbox-item">
                      <input
                        type="checkbox"
                        checked={layers.regions}
                        disabled={regions.length === 0}
                        onChange={() => toggleLayer('regions')}
                      />
                      <span>Evidence Regions ({regions.length})</span>
                    </label>
                  </div>
                ) : (
                  <div className="layer-options-list">
                    <label className="layer-checkbox-item">
                      <input
                        type="checkbox"
                        checked={layers.t1}
                        onChange={() => toggleLayer('t1')}
                      />
                      <span>Original Satellite Image</span>
                    </label>
                    {singleBBoxes.length > 0 && (
                      <label className="layer-checkbox-item">
                        <input
                          type="checkbox"
                          checked={layers.regions}
                          onChange={() => toggleLayer('regions')}
                        />
                        <span>Grounding Boxes ({singleBBoxes.length})</span>
                      </label>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Main View Area */}
      <div className="viewer-content">
        {/* Frame corner decorative elements */}
        <div className="frame-corner top-left"></div>
        <div className="frame-corner top-right"></div>
        <div className="frame-corner bottom-left"></div>
        <div className="frame-corner bottom-right"></div>

        <div
          className="viewer-viewport-container"
          style={{ transform: `scale(${zoomLevel})`, transformOrigin: 'center center' }}
        >
          {/* 1. CROSS-MODAL / OPTICAL + SAR MODE */}
          {isCrossModal ? (
            <div className="bitemporal-view crossmodal-view">
              <div className="split-side optical-side">
                <span className="split-label tech-label">OPTICAL (REFLECTANCE)</span>
                {uploadInfo.opticalInfo?.image_id ? (
                  <img src={imageUrl(uploadInfo.opticalInfo.image_id)} alt="Optical Sensor" />
                ) : (
                  <div className="slot-empty-preview">
                    <span className="tech-label">Awaiting Optical Upload</span>
                  </div>
                )}
                <div className="modality-tag-strip">
                  <span className="tag-pill">RGB / Multispectral</span>
                  <span className="tag-pill">Surface Reflectance</span>
                </div>
              </div>
              <div className="split-divider"></div>
              <div className="split-side sar-side">
                <span className="split-label tech-label">SAR (RADAR BACKSCATTER)</span>
                {uploadInfo.sarInfo?.image_id ? (
                  <img src={imageUrl(uploadInfo.sarInfo.image_id)} alt="SAR Sensor" />
                ) : (
                  <div className="slot-empty-preview">
                    <span className="tech-label">Awaiting SAR Upload</span>
                  </div>
                )}
                <div className="modality-tag-strip">
                  <span className="tag-pill">Microwave Backscatter</span>
                  <span className="tag-pill">Double-Bounce / Roughness</span>
                </div>
              </div>
            </div>
          ) : isBiTemporal ? (
            /* 2. BI-TEMPORAL CHANGE ANALYSIS VIEWS */
            mode === 'mask_only' ? (
              /* Mode: Mask Only */
              <div className="mask-only-view">
                <div className="mask-canvas-wrapper">
                  {maskSrc ? (
                    <>
                      <img
                        src={maskSrc}
                        alt="ChangeFormer Binary Change Mask"
                        className="mask-isolated-img"
                      />
                      <div className="mask-grid-overlay">
                        <span className="grid-dim-label">256 × 256 Model Grid</span>
                        <span className="grid-legend-label">White = Changed (255) | Black = Unchanged (0)</span>
                      </div>
                    </>
                  ) : (
                    <div className="mask-unavailable-box">
                      <AlertCircle size={28} className="text-warning" />
                      <span>Visual change mask unavailable.</span>
                    </div>
                  )}
                </div>
              </div>
            ) : mode === 'overlay' ? (
              /* Mode: Mask Overlay on T2 */
              <div className="overlay-view-wrapper">
                <div className="image-stack-container">
                  {layers.t2 && (
                    <img
                      src={imageUrl(uploadInfo.afterInfo?.image_id)}
                      alt="T2 / After Base"
                      className="base-image"
                    />
                  )}
                  {layers.mask && maskSrc && (
                    <img
                      src={maskSrc}
                      alt="Change Mask Overlay"
                      className="change-mask-overlay-layer"
                      style={{ opacity: opacity }}
                    />
                  )}
                  {/* SVG Connected Component Regions */}
                  {layers.regions && regions.length > 0 && (
                    <svg
                      viewBox={`0 0 ${modelGrid} ${modelGrid}`}
                      className="evidence-svg-overlay"
                      preserveAspectRatio="none"
                    >
                      {regions.map((reg) => {
                        const bbox = reg.bbox || [];
                        if (bbox.length !== 4) return null;
                        const [x1, y1, x2, y2] = bbox;
                        const isSelected = selectedRegion && (selectedRegion.rank === reg.rank || selectedRegion.region_id === reg.region_id);
                        return (
                          <g
                            key={reg.rank || reg.region_id}
                            className={`region-group ${isSelected ? 'selected' : ''}`}
                            onClick={() => setSelectedRegion && setSelectedRegion(reg)}
                          >
                            <rect
                              x={x1}
                              y={y1}
                              width={Math.max(x2 - x1, 4)}
                              height={Math.max(y2 - y1, 4)}
                              className="region-rect"
                            />
                            <text
                              x={x1 + 2}
                              y={Math.max(y1 - 4, 10)}
                              className="region-svg-text"
                            >
                              #{reg.rank} ({reg.contribution_pct}%)
                            </text>
                          </g>
                        );
                      })}
                    </svg>
                  )}
                </div>
                <div className="overlay-view-badge">
                  <span>T2 + ChangeFormer Mask ({Math.round(opacity * 100)}% Opacity)</span>
                </div>
              </div>
            ) : mode === 'evidence' ? (
              /* Mode: Evidence View (T1 and T2 with Bounding Boxes & Mask) */
              <div className="bitemporal-view evidence-comparison-view">
                <div className={`split-side before-side ${!layers.t1 ? 'hidden-layer' : ''}`}>
                  <span className="split-label tech-label">T1 / BEFORE</span>
                  <img src={imageUrl(uploadInfo.beforeInfo?.image_id)} alt="T1" />
                </div>
                <div className="split-divider"></div>
                <div className={`split-side after-side ${!layers.t2 ? 'hidden-layer' : ''}`}>
                  <span className="split-label tech-label">T2 / AFTER + DETECTED EVIDENCE</span>
                  <div className="image-stack-container">
                    <img src={imageUrl(uploadInfo.afterInfo?.image_id)} alt="T2" />
                    {layers.mask && maskSrc && (
                      <img
                        src={maskSrc}
                        alt="Change Mask Overlay"
                        className="change-mask-overlay-layer"
                        style={{ opacity: opacity }}
                      />
                    )}
                    {layers.regions && regions.length > 0 && (
                      <svg
                        viewBox={`0 0 ${modelGrid} ${modelGrid}`}
                        className="evidence-svg-overlay"
                        preserveAspectRatio="none"
                      >
                        {regions.map((reg) => {
                          const bbox = reg.bbox || [];
                          if (bbox.length !== 4) return null;
                          const [x1, y1, x2, y2] = bbox;
                          const isSelected = selectedRegion && (selectedRegion.rank === reg.rank || selectedRegion.region_id === reg.region_id);
                          return (
                            <g
                              key={reg.rank || reg.region_id}
                              className={`region-group ${isSelected ? 'selected' : ''}`}
                              onClick={() => setSelectedRegion && setSelectedRegion(reg)}
                            >
                              <rect
                                x={x1}
                                y={y1}
                                width={Math.max(x2 - x1, 4)}
                                height={Math.max(y2 - y1, 4)}
                                className="region-rect"
                              />
                              <text
                                x={x1 + 2}
                                y={Math.max(y1 - 4, 10)}
                                className="region-svg-text"
                              >
                                #{reg.rank} ({reg.contribution_pct}%)
                              </text>
                            </g>
                          );
                        })}
                      </svg>
                    )}
                  </div>
                </div>
              </div>
            ) : (
              /* Mode: Side-by-Side (Original Comparison) */
              <div className="bitemporal-view">
                <div className={`split-side before-side ${!layers.t1 ? 'hidden-layer' : ''}`}>
                  <span className="split-label tech-label">T1 / BEFORE</span>
                  <img src={imageUrl(uploadInfo.beforeInfo?.image_id)} alt="T1" />
                </div>
                <div className="split-divider"></div>
                <div className={`split-side after-side ${!layers.t2 ? 'hidden-layer' : ''}`}>
                  <span className="split-label tech-label">T2 / AFTER</span>
                  <img src={imageUrl(uploadInfo.afterInfo?.image_id)} alt="T2" />
                </div>
              </div>
            )
          ) : (
            /* 3. SINGLE IMAGE VIEW */
            <div className="single-view">
              <div className="image-stack-container">
                <img src={imageUrl(uploadInfo.image_id)} alt="Satellite upload" />

                {/* Draw grounding bounding boxes if available */}
                {layers.regions && singleBBoxes.length > 0 && (
                  <svg
                    viewBox={`0 0 ${uploadInfo.width || 256} ${uploadInfo.height || 256}`}
                    className="evidence-svg-overlay"
                    preserveAspectRatio="none"
                  >
                    {singleBBoxes.map((box, bIdx) => {
                      if (!Array.isArray(box) || box.length !== 4) return null;
                      const [x1, y1, x2, y2] = box;
                      return (
                        <rect
                          key={bIdx}
                          x={x1}
                          y={y1}
                          width={x2 - x1}
                          height={y2 - y1}
                          className="grounding-bbox"
                        />
                      );
                    })}
                  </svg>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Telemetry Overlay — AUTHENTIC METADATA (NO FABRICATION) */}
        <div className="telemetry-overlay">
          <div className="telemetry-item">
            <MapPin size={12} />
            {bounds && bounds.min_lat !== undefined ? (
              <span>
                {bounds.min_lat.toFixed(4)}°, {bounds.min_lon.toFixed(4)}° ({crsDisplay})
              </span>
            ) : (
              <span>CRS: {crsDisplay}</span>
            )}
          </div>
          <div className="telemetry-item">
            <span>{gsdDisplay}</span>
          </div>
          {changedPct !== null && (
            <div className="telemetry-item telemetry-highlight">
              <Crosshair size={12} />
              <span>ChangeFormer: {changedPct.toFixed(2)}% grid change</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
