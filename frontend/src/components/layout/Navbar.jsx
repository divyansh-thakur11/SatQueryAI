import { Satellite, Search, Layers, Activity, Settings } from 'lucide-react';
import { motion } from 'framer-motion';

export default function Navbar({ onOpenCommandPalette, currentPath, onOpenSettings }) {
  const handleNavClick = (e, path) => {
    e.preventDefault();
    if (path !== window.location.pathname) {
      window.history.pushState({}, '', path);
      window.dispatchEvent(new Event('pushstate'));
    }
  };

  return (
    <motion.header 
      initial={{ y: -20, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      className="navbar"
    >
      <div className="navbar-content">
        <div className="navbar-left">
          <a href="/" onClick={(e) => handleNavClick(e, '/')} className="logo-link flex items-center gap-3">
            <div className="logo-container">
              <Satellite className="logo-icon" size={20} />
            </div>
            <div className="logo-text">
              <h1>SatQuery AI</h1>
              <span className="tagline">INTERACTIVE REMOTE-SENSING INTELLIGENCE</span>
            </div>
          </a>
        </div>

        <nav className="navbar-center">
          <a href="/" onClick={(e) => handleNavClick(e, '/')} className={`nav-link ${currentPath === '/' ? 'active' : ''}`}>Workspace</a>
          <a href="/analysis" onClick={(e) => handleNavClick(e, '/analysis')} className={`nav-link ${currentPath === '/analysis' ? 'active' : ''}`}>Analysis</a>
          <a href="/history" onClick={(e) => handleNavClick(e, '/history')} className={`nav-link ${currentPath === '/history' ? 'active' : ''}`}>History</a>
          <a href="/datasets" onClick={(e) => handleNavClick(e, '/datasets')} className={`nav-link ${currentPath === '/datasets' ? 'active' : ''}`}>Datasets</a>
          <a href="/about" onClick={(e) => handleNavClick(e, '/about')} className={`nav-link ${currentPath === '/about' ? 'active' : ''}`}>About</a>
        </nav>

        <div className="navbar-right">
          <div className="system-status">
            <div className="status-dot online" />
            <span className="tech-label">SYSTEM ONLINE</span>
          </div>
          <button 
            className="command-btn ml-2"
            onClick={onOpenSettings}
            title="Profile Settings"
          >
            <Settings size={14} />
          </button>
          <button 
            className="command-btn"
            onClick={onOpenCommandPalette}
            aria-label="Open command palette"
          >
            <Search size={14} />
            <span>Search</span>
            <kbd>⌘ K</kbd>
          </button>
        </div>
      </div>
    </motion.header>
  );
}
