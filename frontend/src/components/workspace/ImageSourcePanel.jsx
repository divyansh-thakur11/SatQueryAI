import { useRef, useState } from "react";
import { UploadCloud, Image as ImageIcon, Map, RefreshCw } from "lucide-react";
import { uploadImage } from "../../api/client";

export default function ImageSourcePanel({ onUploaded, currentUpload }) {
  const [mode, setMode] = useState("single");
  const singleInputRef = useRef(null);
  const beforeInputRef = useRef(null);
  const afterInputRef = useRef(null);

  const [uploadingState, setUploadingState] = useState({});

  const handleUpload = async (file, slot) => {
    if (!file) return;
    setUploadingState(prev => ({ ...prev, [slot]: true }));
    try {
      const info = await uploadImage(file);
      
      let newUploadState = currentUpload ? { ...currentUpload } : {};
      
      if (mode === 'single') {
        onUploaded({ mode: 'single', image_id: info.image_id, ...info });
      } else {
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
            afterInfo: newUploadState.afterInfo
          });
        } else {
          onUploaded({ mode: 'bi_temporal', ...newUploadState });
        }
      }
    } catch (err) {
      console.error(err);
    } finally {
      setUploadingState(prev => ({ ...prev, [slot]: false }));
    }
  };

  const isSingleReady = mode === 'single' && currentUpload?.mode === 'single' && currentUpload.image_id;

  return (
    <div className="source-panel glass-panel">
      <div className="panel-header">
        <h3 className="tech-label">IMAGE SOURCE</h3>
      </div>

      <div className="tabs">
        <button className={`tab ${mode === 'single' ? 'active' : ''}`} onClick={() => setMode('single')}>
          SINGLE IMAGE
        </button>
        <button className={`tab ${mode === 'bi_temporal' ? 'active' : ''}`} onClick={() => setMode('bi_temporal')}>
          BI-TEMPORAL
        </button>
      </div>

      <div className="source-content">
        {mode === 'single' ? (
          <div className="upload-section">
            {isSingleReady ? (
              <div className="metadata-card">
                <div className="metadata-header">
                  <ImageIcon size={16} className="text-accent" />
                  <span className="filename" title={currentUpload.filename}>{currentUpload.filename}</span>
                  <button className="btn-icon-small" onClick={() => onUploaded(null)} title="Replace">
                    <RefreshCw size={14} />
                  </button>
                </div>
                <div className="metadata-grid">
                  <div className="meta-item"><span className="tech-label">SIZE</span><span>{(currentUpload.size_bytes / 1024).toFixed(1)} KB</span></div>
                  <div className="meta-item"><span className="tech-label">TYPE</span><span>{currentUpload.content_type}</span></div>
                  <div className="meta-item"><span className="tech-label">BANDS</span><span>RGB</span></div>
                  <div className="meta-item"><span className="tech-label">RESOLUTION</span><span>30m GSD</span></div>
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
        ) : (
          <div className="upload-section bitemporal-section">
            <div className="bitemporal-slot">
              <span className="tech-label">IMAGE A (BEFORE)</span>
              {currentUpload?.beforeInfo ? (
                <div className="mini-meta">
                  <span className="truncate">{currentUpload.beforeInfo.filename}</span>
                </div>
              ) : (
                <button className="upload-btn-small" onClick={() => beforeInputRef.current?.click()}>
                  {uploadingState['before'] ? "UPLOADING..." : "SELECT IMAGE"}
                </button>
              )}
              <input ref={beforeInputRef} type="file" className="sr-only" onChange={(e) => handleUpload(e.target.files?.[0], 'before')} />
            </div>

            <div className="bitemporal-slot">
              <span className="tech-label">IMAGE B (AFTER)</span>
              {currentUpload?.afterInfo ? (
                <div className="mini-meta">
                  <span className="truncate">{currentUpload.afterInfo.filename}</span>
                </div>
              ) : (
                <button className="upload-btn-small" onClick={() => afterInputRef.current?.click()}>
                  {uploadingState['after'] ? "UPLOADING..." : "SELECT IMAGE"}
                </button>
              )}
              <input ref={afterInputRef} type="file" className="sr-only" onChange={(e) => handleUpload(e.target.files?.[0], 'after')} />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
