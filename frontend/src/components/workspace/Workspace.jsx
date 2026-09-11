import { useState } from 'react';
import ImageSourcePanel from './ImageSourcePanel';
import SatelliteViewer from './SatelliteViewer';
import AIQueryPanel from './AIQueryPanel';
import TechnicalStrip from '../ui/TechnicalStrip';

export default function Workspace() {
  const [uploadInfo, setUploadInfo] = useState(null);
  const [analysisResult, setAnalysisResult] = useState(null);

  return (
    <section id="workspace" className="workspace-section">
      <div className="workspace-header">
        <h2 className="tech-label">ANALYSIS WORKSPACE</h2>
        <div className="workspace-actions">
          <button className="btn-icon" aria-label="Settings">⚙️</button>
        </div>
      </div>
      
      <div className="workspace-grid">
        {/* Left Panel */}
        <div className="panel-left">
          <ImageSourcePanel onUploaded={setUploadInfo} currentUpload={uploadInfo} />
        </div>

        {/* Center Panel */}
        <div className="panel-center">
          <SatelliteViewer uploadInfo={uploadInfo} analysisResult={analysisResult} />
        </div>

        {/* Right Panel */}
        <div className="panel-right">
          <AIQueryPanel uploadInfo={uploadInfo} onResult={setAnalysisResult} />
        </div>
      </div>

      <TechnicalStrip uploadInfo={uploadInfo} result={analysisResult} />
    </section>
  );
}
