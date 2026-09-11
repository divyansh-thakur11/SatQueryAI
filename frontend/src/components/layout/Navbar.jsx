import { Satellite, Search, Layers, Activity } from 'lucide-react';
import { motion } from 'framer-motion';

export default function Navbar({ onOpenCommandPalette }) {
  return (
    <motion.header 
      initial={{ y: -20, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      className="navbar"
    >
      <div className="navbar-content">
        <div className="navbar-left">
          <div className="logo-container">
            <Satellite className="logo-icon" size={20} />
          </div>
          <div className="logo-text">
            <h1>SatQuery AI</h1>
            <span className="tagline">INTERACTIVE REMOTE-SENSING INTELLIGENCE</span>
          </div>
        </div>

        <nav className="navbar-center">
          <a href="#workspace" className="nav-link active">Workspace</a>
          <a href="#explore" className="nav-link">Explore</a>
          <a href="#history" className="nav-link">History</a>
          <a href="#datasets" className="nav-link">Datasets</a>
          <a href="#about" className="nav-link">About</a>
        </nav>

        <div className="navbar-right">
          <div className="system-status">
            <div className="status-dot online" />
            <span className="tech-label">SYSTEM ONLINE</span>
          </div>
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
