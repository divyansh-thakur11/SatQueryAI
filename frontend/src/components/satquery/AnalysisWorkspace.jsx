import { useState } from 'react';
import ImageSourcePanel from '../workspace/ImageSourcePanel';
import SatelliteViewer from '../workspace/SatelliteViewer';
import AIQueryPanel from '../workspace/AIQueryPanel';
import TechnicalStrip from '../ui/TechnicalStrip';

export default function AnalysisWorkspace() {
  const [uploadInfo, setUploadInfo] = useState(null);
  const [analysisResult, setAnalysisResult] = useState(null);

  return (
    <section id="workspace" className="workspace-section px-6 md:px-8">
      <div className="workspace-header" style={{ justifyContent: 'flex-end' }}>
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
