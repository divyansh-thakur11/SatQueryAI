import { Satellite, ZoomIn, ZoomOut, Maximize, Layers, MapPin } from 'lucide-react';
import { imageUrl } from '../../api/client';

export default function SatelliteViewer({ uploadInfo, analysisResult }) {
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

  const isBiTemporal = uploadInfo.mode === 'bi_temporal';

  return (
    <div className="viewer-panel glass-panel">
      <div className="viewer-toolbar">
        <div className="toolbar-group">
          <button className="toolbar-btn"><ZoomIn size={16} /></button>
          <button className="toolbar-btn"><ZoomOut size={16} /></button>
          <button className="toolbar-btn"><Maximize size={16} /></button>
        </div>
        <div className="toolbar-group">
          <button className="toolbar-btn active"><Layers size={16} /> <span className="tech-label">LAYERS</span></button>
        </div>
      </div>

      <div className="viewer-content">
        {/* Frame corner decorative elements */}
        <div className="frame-corner top-left"></div>
        <div className="frame-corner top-right"></div>
        <div className="frame-corner bottom-left"></div>
        <div className="frame-corner bottom-right"></div>

        {/* Main View */}
        {uploadInfo.mode === 'cross_modal' ? (
          <div className="bitemporal-view crossmodal-view">
            <div className="split-side optical-side">
              <span className="split-label tech-label">OPTICAL</span>
              {uploadInfo.opticalInfo?.image_id ? (
                <img src={imageUrl(uploadInfo.opticalInfo.image_id)} alt="Optical Sensor" />
              ) : (
                <div className="slot-empty-preview">
                  <span className="tech-label">Awaiting Optical Upload</span>
                </div>
              )}
            </div>
            <div className="split-divider"></div>
            <div className="split-side sar-side">
              <span className="split-label tech-label">SAR / RADAR BACKSCATTER</span>
              {uploadInfo.sarInfo?.image_id ? (
                <img src={imageUrl(uploadInfo.sarInfo.image_id)} alt="SAR Sensor" />
              ) : (
                <div className="slot-empty-preview">
                  <span className="tech-label">Awaiting SAR Upload</span>
                </div>
              )}
            </div>
          </div>
        ) : isBiTemporal ? (
          <div className="bitemporal-view">
            {/* Split screen simulation */}
            <div className="split-side before-side">
               <span className="split-label tech-label">IMAGE A (T1)</span>
               <img src={imageUrl(uploadInfo.beforeInfo?.image_id)} alt="T1" />
            </div>
            <div className="split-divider"></div>
            <div className="split-side after-side">
               <span className="split-label tech-label">IMAGE B (T2)</span>
               <img src={imageUrl(uploadInfo.afterInfo?.image_id)} alt="T2" />
            </div>
          </div>
        ) : (
          <div className="single-view">
             <img src={imageUrl(uploadInfo.image_id)} alt="Satellite upload" />
             
             {/* If we have an analysis result mask, overlay it here */}
             {analysisResult?.metadata?.masks?.[0] && (
               <img 
                 className="mask-overlay"
                 src={analysisResult.metadata.masks[0].url ? (analysisResult.metadata.masks[0].url.startsWith("http") ? analysisResult.metadata.masks[0].url : `${import.meta.env.VITE_API_URL || ""}${analysisResult.metadata.masks[0].url}`) : analysisResult.metadata.masks[0].path}
                 alt="Result Mask"
               />
             )}
          </div>
        )}

        {/* Telemetry Overlay */}
        <div className="telemetry-overlay">
          <div className="telemetry-item">
            <MapPin size={12} />
            <span>28.6139° N, 77.2090° E</span>
          </div>
          <div className="telemetry-item">
            <span>GSD: 30m</span>
          </div>
        </div>
      </div>
    </div>
  );
}
