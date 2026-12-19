import { Satellite } from 'lucide-react';

export default function Footer() {
  return (
    <footer className="footer">
      <div className="footer-content">
        <div className="footer-brand">
          <div className="footer-logo">
            <Satellite size={16} />
            <span>SatQuery AI</span>
          </div>
          <div className="footer-tagline tech-label">
            Interactive Remote-Sensing Intelligence
          </div>
        </div>
        
        <div className="footer-links">
          <a href="#">GitHub</a>
          <a href="#">Documentation</a>
          <a href="#">Datasets</a>
          <a href="#">Research</a>
          <a href="#">About</a>
        </div>
      </div>
      <div className="footer-bottom">
        <span className="tech-label">Built for intelligent remote-sensing analysis.</span>
        <span className="tech-label">© {new Date().getFullYear()}</span>
      </div>
    </footer>
  );
}
