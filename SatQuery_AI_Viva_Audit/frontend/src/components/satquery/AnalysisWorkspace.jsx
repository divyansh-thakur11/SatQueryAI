import { useState } from 'react';
import ImageSourcePanel from '../workspace/ImageSourcePanel';
import SatelliteViewer from '../workspace/SatelliteViewer';
import AIQueryPanel from '../workspace/AIQueryPanel';
import TechnicalStrip from '../ui/TechnicalStrip';

export default function AnalysisWorkspace() {
  const [uploadInfo, setUploadInfo] = useState(null);
  const [analysisResult, setAnalysisResult] = useState(null);

  // Coordinated Visual Evidence Viewer State
  const [viewerMode, setViewerMode] = useState('side_by_side');
  const [maskOpacity, setMaskOpacity] = useState(0.65);
  const [activeLayers, setActiveLayers] = useState({ t1: true, t2: true, mask: true, regions: true });
  const [selectedRegion, setSelectedRegion] = useState(null);

  return (
    <section id="workspace" className="workspace-section px-6 md:px-8">
      <div className="workspace-grid">
        {/* Left Panel */}
        <div className="panel-left">
          <ImageSourcePanel onUploaded={setUploadInfo} currentUpload={uploadInfo} />
        </div>

        {/* Center Panel */}
        <div className="panel-center">
          <SatelliteViewer
            uploadInfo={uploadInfo}
            analysisResult={analysisResult}
            viewerMode={viewerMode}
            setViewerMode={setViewerMode}
            maskOpacity={maskOpacity}
            setMaskOpacity={setMaskOpacity}
            activeLayers={activeLayers}
            setActiveLayers={setActiveLayers}
            selectedRegion={selectedRegion}
            setSelectedRegion={setSelectedRegion}
          />
        </div>

        {/* Right Panel */}
        <div className="panel-right">
          <AIQueryPanel
            uploadInfo={uploadInfo}
            onResult={(res) => {
              setAnalysisResult(res);
              // If bi-temporal change mask exists, auto switch to overlay or evidence view
              if (res?.spatial_evidence?.changed_pct !== undefined || res?.visual_evidence?.mask_url) {
                setViewerMode('overlay');
              }
            }}
            viewerMode={viewerMode}
            setViewerMode={setViewerMode}
            maskOpacity={maskOpacity}
            setMaskOpacity={setMaskOpacity}
            selectedRegion={selectedRegion}
            setSelectedRegion={setSelectedRegion}
            activeLayers={activeLayers}
            setActiveLayers={setActiveLayers}
          />
        </div>
      </div>

      <TechnicalStrip uploadInfo={uploadInfo} result={analysisResult} />
    </section>
  );
}
