import { useRef, useState } from "react";
import { UploadCloud, Image as ImageIcon, Radio, Map, RefreshCw, CheckCircle2, X, AlertTriangle, Loader2 } from "lucide-react";
import { uploadImage } from "../../api/client";

const BASE_URL = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

/** Fetch a demo image from the backend demo endpoint and return UploadResponse */
async function loadDemoImage(slot) {
  const res = await fetch(`${BASE_URL}/api/demo/sample/${slot}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Failed to load sample" }));
    throw new Error(err.detail || `Failed to load demo ${slot} (HTTP ${res.status})`);
  }
  return res.json();
}

export default function ImageSourcePanel({ onUploaded, currentUpload }) {
  const [mode, setMode] = useState("single");
  const singleInputRef = useRef(null);
  const beforeInputRef = useRef(null);
  const afterInputRef = useRef(null);
  const opticalInputRef = useRef(null);
  const sarInputRef = useRef(null);
  const [uploadingState, setUploadingState] = useState({});
  const [uploadError, setUploadError] = useState(null);

  const handleModeChange = (newMode) => {
    setMode(newMode);
    setUploadError(null);
    onUploaded(null);
  };

  const handleUpload = async (file, slot) => {
    if (!file) return;
    setUploadError(null);
    setUploadingState(prev => ({ ...prev, [slot]: true }));
    try {
      const info = await uploadImage(file);
      applyUploadResult(info, slot);
    } catch (err) {
      setUploadError(err.message || "Upload failed");
    } finally {
      setUploadingState(prev => ({ ...prev, [slot]: false }));
    }
  };

  const applyUploadResult = (info, slot) => {
    let newUploadState = currentUpload ? { ...currentUpload } : {};
    if (mode === 'single') {
      const mod = info.inferred_modality || 'optical';
      const asset_metadata = {
        "0": {
          modality: mod,
          filename: info.original_filename || info.filename,
          ...(info.acquisition_timestamp ? { acquisition_timestamp: info.acquisition_timestamp } : {}),
        },
        [info.image_id]: {
          modality: mod,
          filename: info.original_filename || info.filename,
          ...(info.acquisition_timestamp ? { acquisition_timestamp: info.acquisition_timestamp } : {}),
        },
      };
      onUploaded({
        mode: 'single',
        image_id: info.image_id,
        selected_modality: mod,
        asset_metadata,
        ...info,
      });
    } else if (mode === 'bi_temporal') {
      if (slot === 'before') {
        newUploadState = { ...newUploadState, beforeInfo: info };
      } else {
        newUploadState = { ...newUploadState, afterInfo: info };
      }
      if (newUploadState.beforeInfo && newUploadState.afterInfo) {
        const b = newUploadState.beforeInfo;
        const a = newUploadState.afterInfo;
        const bMod = b.inferred_modality && b.inferred_modality !== 'unknown' ? b.inferred_modality : 'optical';
        const aMod = a.inferred_modality && a.inferred_modality !== 'unknown' ? a.inferred_modality : 'optical';
        const asset_metadata = {
          "0": {
            modality: bMod,
            filename: b.original_filename || b.filename,
            ...(b.acquisition_timestamp ? { acquisition_timestamp: b.acquisition_timestamp } : {}),
          },
          "1": {
            modality: aMod,
            filename: a.original_filename || a.filename,
            ...(a.acquisition_timestamp ? { acquisition_timestamp: a.acquisition_timestamp } : {}),
          },
        };
        onUploaded({
          mode: 'bi_temporal',
          input_type: 'BI_TEMPORAL',
          image_ids: [b.image_id, a.image_id],
          beforeInfo: b,
          afterInfo: a,
          asset_metadata,
        });
      } else {
        onUploaded({ mode: 'bi_temporal', ...newUploadState });
      }
    } else if (mode === 'cross_modal') {
      if (slot === 'optical') {
        newUploadState = { ...newUploadState, opticalInfo: info };
      } else if (slot === 'sar') {
        newUploadState = { ...newUploadState, sarInfo: info };
      }
      const opt = newUploadState.opticalInfo;
      const sar = newUploadState.sarInfo;
      const image_ids = [];
      const asset_metadata = {};
      if (opt?.image_id) {
        const optMod = opt.inferred_modality === 'multispectral' ? 'multispectral' : 'optical';
        image_ids.push(opt.image_id);
        asset_metadata["0"] = { modality: optMod, filename: opt.original_filename || opt.filename };
        asset_metadata[opt.image_id] = { modality: optMod, filename: opt.original_filename || opt.filename };
      }
      if (sar?.image_id) {
        image_ids.push(sar.image_id);
        const sarIdx = opt?.image_id ? "1" : "0";
        asset_metadata[sarIdx] = { modality: "sar", filename: sar.original_filename || sar.filename };
        asset_metadata[sar.image_id] = { modality: "sar", filename: sar.original_filename || sar.filename };
      }
      onUploaded({
        mode: 'cross_modal',
        input_type: 'CROSS_MODAL',
        opticalInfo: opt,
        sarInfo: sar,
        image_ids: image_ids,
        asset_metadata: asset_metadata,
      });
    }
  };

  const handleSingleModalityChange = (newModality) => {
    if (!currentUpload || !currentUpload.image_id) return;
    const asset_metadata = {
      "0": {
        modality: newModality,
        filename: currentUpload.original_filename || currentUpload.filename,
        ...(currentUpload.acquisition_timestamp ? { acquisition_timestamp: currentUpload.acquisition_timestamp } : {}),
      },
      [currentUpload.image_id]: {
        modality: newModality,
        filename: currentUpload.original_filename || currentUpload.filename,
        ...(currentUpload.acquisition_timestamp ? { acquisition_timestamp: currentUpload.acquisition_timestamp } : {}),
      },
    };
    onUploaded({
      ...currentUpload,
      selected_modality: newModality,
      inferred_modality: newModality,
      requires_modality_confirmation: false,
      asset_metadata,
    });
  };

  /** Load the single-image demo dataset from backend */
  const handleLoadSampleSingle = async () => {
    setUploadError(null);
    setUploadingState(prev => ({ ...prev, sample_single: true }));
    try {
      const info = await loadDemoImage("single");
      applyUploadResult(info, 'single');
    } catch (err) {
      setUploadError(err.message || "Failed to load sample");
    } finally {
      setUploadingState(prev => ({ ...prev, sample_single: false }));
    }
  };

  /** Load bi-temporal demo pair: both T1 and T2 from backend */
  const handleLoadSamplePair = async () => {
    setUploadError(null);
    setUploadingState(prev => ({ ...prev, sample_pair: true }));
    try {
      const [beforeInfo, afterInfo] = await Promise.all([
        loadDemoImage("before"),
        loadDemoImage("after"),
      ]);
      onUploaded({
        mode: 'bi_temporal',
        input_type: 'BI_TEMPORAL',
        image_ids: [beforeInfo.image_id, afterInfo.image_id],
        beforeInfo,
        afterInfo,
        asset_metadata: {
          "0": { modality: beforeInfo.inferred_modality || "optical", filename: beforeInfo.original_filename || beforeInfo.filename },
          "1": { modality: afterInfo.inferred_modality || "optical", filename: afterInfo.original_filename || afterInfo.filename },
        },
      });
    } catch (err) {
      setUploadError(err.message || "Failed to load sample pair");
    } finally {
      setUploadingState(prev => ({ ...prev, sample_pair: false }));
    }
  };

  /** Load Optical + SAR demo pair from backend */
  const handleLoadSampleCrossModal = async () => {
    setUploadError(null);
    setUploadingState(prev => ({ ...prev, sample_crossmodal: true }));
    try {
      const [opticalInfo, sarInfo] = await Promise.all([
        loadDemoImage("optical"),
        loadDemoImage("sar"),
      ]);
      const asset_metadata = {
        "0": { modality: "optical", filename: opticalInfo.original_filename || opticalInfo.filename },
        [opticalInfo.image_id]: { modality: "optical", filename: opticalInfo.original_filename || opticalInfo.filename },
        "1": { modality: "sar", filename: sarInfo.original_filename || sarInfo.filename },
        [sarInfo.image_id]: { modality: "sar", filename: sarInfo.original_filename || sarInfo.filename },
      };
      onUploaded({
        mode: 'cross_modal',
        input_type: 'CROSS_MODAL',
        opticalInfo,
        sarInfo,
        image_ids: [opticalInfo.image_id, sarInfo.image_id],
        asset_metadata,
      });
    } catch (err) {
      setUploadError(err.message || "Failed to load Optical+SAR sample pair");
    } finally {
      setUploadingState(prev => ({ ...prev, sample_crossmodal: false }));
    }
  };

  const handleRemoveCrossModalSlot = (slot) => {
    if (!currentUpload) return;
    const newUploadState = { ...currentUpload };
    if (slot === 'optical') delete newUploadState.opticalInfo;
    else if (slot === 'sar') delete newUploadState.sarInfo;
    const opt = newUploadState.opticalInfo;
    const sar = newUploadState.sarInfo;
    const image_ids = [];
    const asset_metadata = {};
    if (opt?.image_id) {
      image_ids.push(opt.image_id);
      asset_metadata["0"] = { modality: "optical", filename: opt.filename };
      asset_metadata[opt.image_id] = { modality: "optical", filename: opt.filename };
    }
    if (sar?.image_id) {
      image_ids.push(sar.image_id);
      const sarIdx = opt?.image_id ? "1" : "0";
      asset_metadata[sarIdx] = { modality: "sar", filename: sar.filename };
      asset_metadata[sar.image_id] = { modality: "sar", filename: sar.filename };
    }
    onUploaded({ mode: 'cross_modal', input_type: 'CROSS_MODAL', opticalInfo: opt, sarInfo: sar, image_ids, asset_metadata });
  };

  const isSingleReady = mode === 'single' && currentUpload?.mode === 'single' && currentUpload.image_id;

  return (
    <div className="source-panel glass-panel">
      <div className="panel-header">
        <h3 className="tech-label">IMAGE SOURCE</h3>
      </div>
      <div className="tabs">
        <button id="tab-mode-single" className={`tab ${mode === 'single' ? 'active' : ''}`} onClick={() => handleModeChange('single')}>
          SINGLE
        </button>
        <button id="tab-mode-bitemporal" className={`tab ${mode === 'bi_temporal' ? 'active' : ''}`} onClick={() => handleModeChange('bi_temporal')}>
          BI-TEMPORAL
        </button>
        <button id="tab-mode-crossmodal" className={`tab ${mode === 'cross_modal' ? 'active' : ''}`} onClick={() => handleModeChange('cross_modal')}>
          OPTICAL + SAR
        </button>
      </div>

      {/* Upload error banner */}
      {uploadError && (
        <div style={{ margin: '8px 0', padding: '8px 10px', background: 'rgba(239,68,68,0.12)', border: '1px solid rgba(239,68,68,0.4)', borderRadius: '6px', display: 'flex', alignItems: 'flex-start', gap: '8px' }}>
          <AlertTriangle size={14} style={{ color: '#f87171', flexShrink: 0, marginTop: 2 }} />
          <div style={{ flex: 1 }}>
            <span style={{ fontSize: '0.7rem', fontWeight: 700, letterSpacing: '0.08em', color: '#f87171', display: 'block' }}>UPLOAD ERROR</span>
            <span style={{ fontSize: '0.78rem', color: '#fca5a5' }}>{uploadError}</span>
          </div>
          <button onClick={() => setUploadError(null)} style={{ background: 'none', border: 'none', color: '#f87171', cursor: 'pointer', padding: 0 }}>
            <X size={14} />
          </button>
        </div>
      )}

      <div className="source-content">
        {/* ── SINGLE MODE ── */}
        {mode === 'single' && (
          <div className="upload-section">
            {isSingleReady ? (
              <div className="metadata-card">
                <div className="metadata-header">
                  <ImageIcon size={16} className="text-accent" />
                  <span className="filename" title={currentUpload.original_filename || currentUpload.filename}>
                    {currentUpload.original_filename || currentUpload.filename}
                  </span>
                  <button className="btn-icon-small" onClick={() => onUploaded(null)} title="Replace image">
                    <RefreshCw size={14} />
                  </button>
                </div>
                <div className="metadata-grid">
                  <div className="meta-item">
                    <span className="tech-label">DIMENSIONS</span>
                    <span>
                      {currentUpload.width && currentUpload.height
                        ? `${currentUpload.width} × ${currentUpload.height} px`
                        : "N/A"}
                    </span>
                  </div>
                  <div className="meta-item">
                    <span className="tech-label">BANDS / DTYPE</span>
                    <span>
                      {currentUpload.band_count ? `${currentUpload.band_count} band(s)` : "N/A"}
                      {currentUpload.dtype ? ` (${currentUpload.dtype})` : ""}
                    </span>
                  </div>
                  <div className="meta-item">
                    <span className="tech-label">CRS / DRIVER</span>
                    <span>
                      {currentUpload.crs || "Uncalibrated"}
                      {currentUpload.driver ? ` [${currentUpload.driver}]` : ""}
                    </span>
                  </div>
                  <div className="meta-item">
                    <span className="tech-label">MODALITY</span>
                    <select
                      aria-label="Image Modality"
                      value={currentUpload.selected_modality || currentUpload.inferred_modality || "optical"}
                      onChange={(e) => handleSingleModalityChange(e.target.value)}
                      style={{
                        background: "rgba(15, 23, 42, 0.85)",
                        border: "1px solid rgba(56, 189, 248, 0.35)",
                        borderRadius: "4px",
                        color: "#e2e8f0",
                        fontSize: "0.72rem",
                        padding: "2px 4px",
                        textTransform: "uppercase",
                      }}
                    >
                      <option value="optical">OPTICAL</option>
                      <option value="multispectral">MULTISPECTRAL</option>
                      <option value="sar">SAR (RADAR)</option>
                      <option value="unknown">UNKNOWN</option>
                    </select>
                  </div>
                  <div className="meta-item">
                    <span className="tech-label">NODATA</span>
                    <span>
                      {currentUpload.nodata !== null && currentUpload.nodata !== undefined
                        ? `${currentUpload.nodata}${currentUpload.has_nodata_pixels ? ` (${currentUpload.nodata_pct}%)` : ""}`
                        : "None"}
                    </span>
                  </div>
                  <div className="meta-item">
                    <span className="tech-label">ACQUISITION</span>
                    <span>{currentUpload.acquisition_timestamp || "Not in metadata"}</span>
                  </div>
                </div>
                {currentUpload.requires_modality_confirmation && (
                  <div
                    style={{
                      marginTop: "6px",
                      padding: "6px 8px",
                      background: "rgba(245, 158, 11, 0.14)",
                      border: "1px solid rgba(245, 158, 11, 0.4)",
                      borderRadius: "4px",
                      fontSize: "0.72rem",
                      color: "#fcd34d",
                    }}
                  >
                    Modality auto-detection is ambiguous ({currentUpload.inferred_modality || "unknown"}). Please confirm sensor modality above.
                  </div>
                )}
              </div>
            ) : (
              <div className="upload-dropzone" onClick={() => singleInputRef.current?.click()}>
                {uploadingState['single'] ? (
                  <div className="uploading-indicator">
                    <div className="spinner"></div>
                    <span className="tech-label">UPLOADING...</span>
                  </div>
                ) : (
                  <>
                    <UploadCloud size={24} className="text-muted" />
                    <span className="upload-text">Upload satellite imagery</span>
                    <span className="tech-label text-muted">GeoTIFF, PNG, JPG</span>
                  </>
                )}
                <input ref={singleInputRef} type="file" accept=".tif,.tiff,.png,.jpg,.jpeg,.webp" className="sr-only" onChange={(e) => handleUpload(e.target.files?.[0], 'single')} />
              </div>
            )}
            <div className="sample-datasets">
              <span className="tech-label">SAMPLE DATASETS</span>
              <button
                id="btn-load-sample-single"
                className="sample-btn"
                onClick={handleLoadSampleSingle}
                disabled={uploadingState['sample_single']}
                title="Load bundled Landsat demo image"
              >
                {uploadingState['sample_single']
                  ? <><Loader2 size={14} style={{ animation: 'spin 1s linear infinite' }} /> Loading...</>
                  : <><Map size={14} /> Landsat Sample</>
                }
              </button>
            </div>
          </div>
        )}

        {/* ── BI-TEMPORAL MODE ── */}
        {mode === 'bi_temporal' && (
          <div className="upload-section bitemporal-section">
            <div className="bitemporal-slot">
              <span className="tech-label">IMAGE A (BEFORE / T1)</span>
              {currentUpload?.beforeInfo ? (
                <div className="mini-meta">
                  <div className="slot-info">
                    <span className="truncate">{currentUpload.beforeInfo.original_filename || currentUpload.beforeInfo.filename}</span>
                    <span className="filesize">
                      {currentUpload.beforeInfo.width && currentUpload.beforeInfo.height
                        ? `${currentUpload.beforeInfo.width}×${currentUpload.beforeInfo.height}px`
                        : `${(currentUpload.beforeInfo.size_bytes / 1024).toFixed(1)} KB`}
                      {currentUpload.beforeInfo.band_count ? ` • ${currentUpload.beforeInfo.band_count}B (${currentUpload.beforeInfo.dtype || 'uint8'})` : ""}
                      {currentUpload.beforeInfo.crs ? ` • ${currentUpload.beforeInfo.crs}` : ""}
                    </span>
                  </div>
                  <button className="btn-icon-small" onClick={() => onUploaded({ ...currentUpload, beforeInfo: null })} title="Replace">
                    <RefreshCw size={12} />
                  </button>
                </div>
              ) : (
                <button id="btn-upload-before" className="upload-btn-small" onClick={() => beforeInputRef.current?.click()} disabled={uploadingState['before']}>
                  {uploadingState['before'] ? "UPLOADING..." : "SELECT BEFORE IMAGE"}
                </button>
              )}
              <input id="input-file-before" ref={beforeInputRef} type="file" className="sr-only" onChange={(e) => handleUpload(e.target.files?.[0], 'before')} />
            </div>
            <div className="bitemporal-slot">
              <span className="tech-label">IMAGE B (AFTER / T2)</span>
              {currentUpload?.afterInfo ? (
                <div className="mini-meta">
                  <div className="slot-info">
                    <span className="truncate">{currentUpload.afterInfo.original_filename || currentUpload.afterInfo.filename}</span>
                    <span className="filesize">
                      {currentUpload.afterInfo.width && currentUpload.afterInfo.height
                        ? `${currentUpload.afterInfo.width}×${currentUpload.afterInfo.height}px`
                        : `${(currentUpload.afterInfo.size_bytes / 1024).toFixed(1)} KB`}
                      {currentUpload.afterInfo.band_count ? ` • ${currentUpload.afterInfo.band_count}B (${currentUpload.afterInfo.dtype || 'uint8'})` : ""}
                      {currentUpload.afterInfo.crs ? ` • ${currentUpload.afterInfo.crs}` : ""}
                    </span>
                  </div>
                  <button className="btn-icon-small" onClick={() => onUploaded({ ...currentUpload, afterInfo: null })} title="Replace">
                    <RefreshCw size={12} />
                  </button>
                </div>
              ) : (
                <button id="btn-upload-after" className="upload-btn-small" onClick={() => afterInputRef.current?.click()} disabled={uploadingState['after']}>
                  {uploadingState['after'] ? "UPLOADING..." : "SELECT AFTER IMAGE"}
                </button>
              )}
              <input id="input-file-after" ref={afterInputRef} type="file" className="sr-only" onChange={(e) => handleUpload(e.target.files?.[0], 'after')} />
            </div>
            {/* Sample pair button */}
            <div className="sample-datasets">
              <span className="tech-label">SAMPLE DATASETS</span>
              <button
                id="btn-load-sample-pair"
                className="sample-btn"
                onClick={handleLoadSamplePair}
                disabled={uploadingState['sample_pair']}
                title="Load bundled bi-temporal demo pair"
              >
                {uploadingState['sample_pair']
                  ? <><Loader2 size={14} style={{ animation: 'spin 1s linear infinite' }} /> Loading Pair...</>
                  : <><Map size={14} /> Load Sample Pair</>
                }
              </button>
            </div>
          </div>
        )}

        {/* ── OPTICAL + SAR MODE ── */}
        {mode === 'cross_modal' && (
          <div className="upload-section crossmodal-section">
            <div className="crossmodal-banner">
              <span className="tech-label text-accent">OPTICAL + SAR CROSS-MODAL</span>
              <p className="subtext">Joint multi-sensor analysis fusing optical reflectance and radar backscatter.</p>
            </div>
            {/* Optical Slot */}
            <div className="modal-slot">
              <div className="slot-header">
                <span className="tech-label">OPTICAL / MULTISPECTRAL</span>
                {currentUpload?.opticalInfo && (
                  <span className="slot-verified"><CheckCircle2 size={12} className="text-success" /> READY</span>
                )}
              </div>
              {currentUpload?.opticalInfo ? (
                <div className="mini-meta">
                  <ImageIcon size={14} className="text-accent" />
                  <div className="slot-info">
                    <span className="truncate filename">{currentUpload.opticalInfo.original_filename || currentUpload.opticalInfo.filename}</span>
                    <span className="filesize">
                      {currentUpload.opticalInfo.width && currentUpload.opticalInfo.height
                        ? `${currentUpload.opticalInfo.width}×${currentUpload.opticalInfo.height}px`
                        : `${(currentUpload.opticalInfo.size_bytes / 1024).toFixed(1)} KB`}
                      {currentUpload.opticalInfo.band_count ? ` • ${currentUpload.opticalInfo.band_count}B (${currentUpload.opticalInfo.dtype || 'uint8'})` : ""}
                      {currentUpload.opticalInfo.inferred_modality ? ` • ${currentUpload.opticalInfo.inferred_modality.toUpperCase()}` : ""}
                    </span>
                  </div>
                  <button className="btn-icon-small" onClick={() => handleRemoveCrossModalSlot('optical')} title="Remove/Replace Optical Image">
                    <X size={14} />
                  </button>
                </div>
              ) : (
                <button className="upload-btn-small" onClick={() => opticalInputRef.current?.click()} disabled={uploadingState['optical']}>
                  <UploadCloud size={14} />
                  {uploadingState['optical'] ? "UPLOADING OPTICAL..." : "UPLOAD OPTICAL IMAGE"}
                </button>
              )}
              <input ref={opticalInputRef} type="file" accept=".tif,.tiff,.png,.jpg,.jpeg,.webp" className="sr-only" onChange={(e) => handleUpload(e.target.files?.[0], 'optical')} />
            </div>
            {/* SAR Slot */}
            <div className="modal-slot">
              <div className="slot-header">
                <span className="tech-label">SAR (RADAR BACKSCATTER)</span>
                {currentUpload?.sarInfo && (
                  <span className="slot-verified"><CheckCircle2 size={12} className="text-success" /> READY</span>
                )}
              </div>
              {currentUpload?.sarInfo ? (
                <div className="mini-meta">
                  <Radio size={14} className="text-accent" />
                  <div className="slot-info">
                    <span className="truncate filename">{currentUpload.sarInfo.original_filename || currentUpload.sarInfo.filename}</span>
                    <span className="filesize">
                      {currentUpload.sarInfo.width && currentUpload.sarInfo.height
                        ? `${currentUpload.sarInfo.width}×${currentUpload.sarInfo.height}px`
                        : `${(currentUpload.sarInfo.size_bytes / 1024).toFixed(1)} KB`}
                      {currentUpload.sarInfo.band_count ? ` • ${currentUpload.sarInfo.band_count}B (${currentUpload.sarInfo.dtype || 'uint8'})` : ""}
                      {currentUpload.sarInfo.inferred_modality ? ` • ${currentUpload.sarInfo.inferred_modality.toUpperCase()}` : ""}
                    </span>
                  </div>
                  <button className="btn-icon-small" onClick={() => handleRemoveCrossModalSlot('sar')} title="Remove/Replace SAR Image">
                    <X size={14} />
                  </button>
                </div>
              ) : (
                <button className="upload-btn-small" onClick={() => sarInputRef.current?.click()} disabled={uploadingState['sar']}>
                  <Radio size={14} />
                  {uploadingState['sar'] ? "UPLOADING SAR..." : "UPLOAD SAR IMAGE"}
                </button>
              )}
              <input ref={sarInputRef} type="file" accept=".tif,.tiff,.png,.jpg,.jpeg" className="sr-only" onChange={(e) => handleUpload(e.target.files?.[0], 'sar')} />
            </div>
            <div className="sample-datasets">
              <span className="tech-label">SAMPLE DATASETS</span>
              <button
                id="btn-load-sample-crossmodal"
                className="sample-btn"
                onClick={handleLoadSampleCrossModal}
                disabled={uploadingState['sample_crossmodal']}
                title="Load bundled Sentinel-2 Optical + Sentinel-1 SAR sample pair"
              >
                {uploadingState['sample_crossmodal']
                  ? <><Loader2 size={14} style={{ animation: 'spin 1s linear infinite' }} /> Loading Pair...</>
                  : <><Map size={14} /> Load Sentinel-1/2 Pair</>
                }
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

