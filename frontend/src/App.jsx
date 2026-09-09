/**
 * App.jsx — Root application component.
 *
 * Manages the single piece of shared state (uploadInfo) that flows
 * from ImageUploadPanel to AnalysisPanel.
 */
import { useState } from "react";
import Header from "./components/Header";
import ImageUploadPanel from "./components/ImageUploadPanel";
import AnalysisPanel from "./components/AnalysisPanel";

export default function App() {
  // uploadInfo is set by ImageUploadPanel and consumed by AnalysisPanel
  const [uploadInfo, setUploadInfo] = useState(null);

  return (
    <div className="app-shell">
      <Header />

      <main className="workspace" role="main" aria-label="SatQuery AI workspace">
        <ImageUploadPanel onUploaded={setUploadInfo} />
        <AnalysisPanel uploadInfo={uploadInfo} />
      </main>

      <footer className="app-footer" role="contentinfo">
        SatQuery AI — Interactive Remote-Sensing Intelligence · MVP v0.1.0
      </footer>
    </div>
  );
}
