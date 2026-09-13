import { useRef, useState } from "react";
import { UploadCloud, Image as ImageIcon, Radio, Map, RefreshCw, CheckCircle2, X } from "lucide-react";
import { uploadImage } from "../../api/client";
export default function ImageSourcePanel({ onUploaded, currentUpload }) {
  const [mode, setMode] = useState("single");
  const singleInputRef = useRef(null);
  const beforeInputRef = useRef(null);
  const afterInputRef = useRef(null);
  const opticalInputRef = useRef(null);
  const sarInputRef = useRef(null);
  const [uploadingState, setUploadingState] = useState({});
  const handleModeChange = (newMode) => {
    setMode(newMode);
    onUploaded(null);
  };
  const handleUpload = async (file, slot) => {
    if (!file) return;
    setUploadingState(prev => ({ ...prev, [slot]: true }));
    try {
      const info = await uploadImage(file);
      let newUploadState = currentUpload ? { ...currentUpload } : {};
      if (mode === 'single') {
        onUploaded({ mode: 'single', image_id: info.image_id, ...info });
      } else if (mode === 'bi_temporal') {
        if (slot === 'before') {
          newUploadState = { ...newUploadState, beforeInfo: info };
        } else {
          newUploadState = { ...newUploadState, afterInfo: info };
        }
        if (newUploadState.beforeInfo && newUploadState.afterInfo) {
          onUploaded({
            mode: 'bi_temporal',
            input_type: 'BI_TEMPORAL',
            image_ids: [newUploadState.beforeInfo.image_id, newUploadState.afterInfo.image_id],
            beforeInfo: newUploadState.beforeInfo,
            afterInfo: newUploadState.afterInfo,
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
        onUploaded({
          mode: 'cross_modal',
          input_type: 'CROSS_MODAL',
          opticalInfo: opt,
          sarInfo: sar,
          image_ids: image_ids,
          asset_metadata: asset_metadata,
        });
      }
    } catch (err) {
      console.error("Upload error:", err);
      alert(`Upload failed: ${err.message || err}`);
    } finally {
      setUploadingState(prev => ({ ...prev, [slot]: false }));
    }
  };
  const handleRemoveCrossModalSlot = (slot) => {
    if (!currentUpload) return;
    const newUploadState = { ...currentUpload };
    if (slot === 'optical') {
      delete newUploadState.opticalInfo;
    } else if (slot === 'sar') {
      delete newUploadState.sarInfo;
    }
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
    onUploaded({
      mode: 'cross_modal',
      input_type: 'CROSS_MODAL',
      opticalInfo: opt,
      sarInfo: sar,
      image_ids: image_ids,
      asset_metadata: asset_metadata,
    });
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
      <div className="source-content">
        {mode === 'single' && (
          <div className="upload-section">
            {isSingleReady ? (
              <div className="metadata-card">
                <div className="metadata-header">
                  <ImageIcon size={16} className="text-accent" />
                  <span className="filename" title={currentUpload.filename}>{currentUpload.filename}</span>
                  <button className="btn-icon-small" onClick={() => onUploaded(null)} title="Replace image">
                    <RefreshCw size={14} />
                  </button>
                </div>
                <div className="metadata-grid">
                  <div className="meta-item"><span className="tech-label">SIZE</span><span>{(currentUpload.size_bytes / 1024).toFixed(1)} KB</span></div>
                  <div className="meta-item"><span className="tech-label">TYPE</span><span>{currentUpload.content_type}</span></div>
                  <div className="meta-item"><span className="tech-label">BANDS</span><span>RGB</span></div>
                  <div className="meta-item"><span className="tech-label">MODALITY</span><span>OPTICAL</span></div>
                </div>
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
                <input ref={singleInputRef} type="file" className="sr-only" onChange={(e) => handleUpload(e.target.files?.[0], 'single')} />
              </div>
            )}
            <div className="sample-datasets">
              <span className="tech-label">SAMPLE DATASETS</span>
              <button className="sample-btn"><Map size={14} /> Landsat Sample</button>
            </div>
          </div>
        )}
        {mode === 'bi_temporal' && (
          <div className="upload-section bitemporal-section">
            <div className="bitemporal-slot">
              <span className="tech-label">IMAGE A (BEFORE / T1)</span>
              {currentUpload?.beforeInfo ? (
                <div className="mini-meta">
                  <span className="truncate">{currentUpload.beforeInfo.filename}</span>
                  <button className="btn-icon-small" onClick={() => onUploaded({ ...currentUpload, beforeInfo: null })} title="Replace">
                    <RefreshCw size={12} />
                  </button>
                </div>
              ) : (
                <button id="btn-upload-before" className="upload-btn-small" onClick={() => beforeInputRef.current?.click()}>
                  {uploadingState['before'] ? "UPLOADING..." : "SELECT BEFORE IMAGE"}
                </button>
              )}
              <input id="input-file-before" ref={beforeInputRef} type="file" className="sr-only" onChange={(e) => handleUpload(e.target.files?.[0], 'before')} />
            </div>
            <div className="bitemporal-slot">
              <span className="tech-label">IMAGE B (AFTER / T2)</span>
              {currentUpload?.afterInfo ? (
                <div className="mini-meta">
                  <span className="truncate">{currentUpload.afterInfo.filename}</span>
                  <button className="btn-icon-small" onClick={() => onUploaded({ ...currentUpload, afterInfo: null })} title="Replace">
                    <RefreshCw size={12} />
                  </button>
                </div>
              ) : (
                <button id="btn-upload-after" className="upload-btn-small" onClick={() => afterInputRef.current?.click()}>
                  {uploadingState['after'] ? "UPLOADING..." : "SELECT AFTER IMAGE"}
                </button>
              )}
              <input id="input-file-after" ref={afterInputRef} type="file" className="sr-only" onChange={(e) => handleUpload(e.target.files?.[0], 'after')} />
            </div>
          </div>
        )}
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
                    <span className="truncate filename">{currentUpload.opticalInfo.filename}</span>
                    <span className="filesize">{(currentUpload.opticalInfo.size_bytes / 1024).toFixed(1)} KB</span>
                  </div>
                  <button
                    className="btn-icon-small"
                    onClick={() => handleRemoveCrossModalSlot('optical')}
                    title="Remove/Replace Optical Image"
                  >
                    <X size={14} />
                  </button>
                </div>
              ) : (
                <button
                  className="upload-btn-small"
                  onClick={() => opticalInputRef.current?.click()}
                  disabled={uploadingState['optical']}
                >
                  <UploadCloud size={14} />
                  {uploadingState['optical'] ? "UPLOADING OPTICAL..." : "UPLOAD OPTICAL IMAGE"}
                </button>
              )}
              <input
                ref={opticalInputRef}
                type="file"
                accept=".tif,.tiff,.png,.jpg,.jpeg,.webp"
                className="sr-only"
                onChange={(e) => handleUpload(e.target.files?.[0], 'optical')}
              />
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
                    <span className="truncate filename">{currentUpload.sarInfo.filename}</span>
                    <span className="filesize">{(currentUpload.sarInfo.size_bytes / 1024).toFixed(1)} KB</span>
                  </div>
                  <button
                    className="btn-icon-small"
                    onClick={() => handleRemoveCrossModalSlot('sar')}
                    title="Remove/Replace SAR Image"
                  >
                    <X size={14} />
                  </button>
                </div>
              ) : (
                <button
                  className="upload-btn-small"
                  onClick={() => sarInputRef.current?.click()}
                  disabled={uploadingState['sar']}
                >
                  <Radio size={14} />
                  {uploadingState['sar'] ? "UPLOADING SAR..." : "UPLOAD SAR IMAGE"}
                </button>
              )}
              <input
                ref={sarInputRef}
                type="file"
                accept=".tif,.tiff,.png,.jpg,.jpeg"
                className="sr-only"
                onChange={(e) => handleUpload(e.target.files?.[0], 'sar')}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
