import { Eye, BrainCircuit, ActivitySquare } from 'lucide-react';

export default function FeatureSection() {
  return (
    <section className="feature-section">
      <div className="feature-header">
        <h2>ONE IMAGE.<br/>MANY QUESTIONS.</h2>
        <p>SatQuery AI allows researchers, analysts, and developers to interact with remote-sensing imagery through natural language.</p>
      </div>

      <div className="feature-grid">
        <div className="feature-card glass-panel">
          <div className="feature-card-header">
            <span className="tech-label">01</span>
            <Eye size={20} className="feature-icon" />
          </div>
          <h3>VISION</h3>
          <p>Understand objects, land cover, infrastructure, vegetation, water and more.</p>
        </div>

        <div className="feature-card glass-panel">
          <div className="feature-card-header">
            <span className="tech-label">02</span>
            <BrainCircuit size={20} className="feature-icon" />
          </div>
          <h3>REASONING</h3>
          <p>Ask natural-language questions about spatial relationships and visual patterns.</p>
        </div>

        <div className="feature-card glass-panel">
          <div className="feature-card-header">
            <span className="tech-label">03</span>
            <ActivitySquare size={20} className="feature-icon" />
          </div>
          <h3>CHANGE</h3>
          <p>Compare imagery across time to identify meaningful environmental and urban changes.</p>
        </div>
      </div>
    </section>
  );
}
