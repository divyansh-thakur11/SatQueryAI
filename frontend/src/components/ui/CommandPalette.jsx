import { motion, AnimatePresence } from 'framer-motion';
import { Search, ImagePlus, History, Layers, Maximize, Trash2, X } from 'lucide-react';
import { useState, useEffect } from 'react';

export default function CommandPalette({ isOpen, onClose }) {
  const [search, setSearch] = useState("");

  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    if (isOpen) window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  const commands = [
    { icon: <ImagePlus size={16} />, label: "New Analysis" },
    { icon: <Search size={16} />, label: "Load Demo Dataset" },
    { icon: <Layers size={16} />, label: "Toggle Vision Layers" },
    { icon: <History size={16} />, label: "Open History" },
    { icon: <Maximize size={16} />, label: "Fullscreen Viewer" },
    { icon: <Trash2 size={16} />, label: "Clear Workspace" },
  ];

  const filtered = commands.filter(c => c.label.toLowerCase().includes(search.toLowerCase()));

  return (
    <AnimatePresence>
      {isOpen && (
        <>
          <motion.div 
            initial={{ opacity: 0 }} 
            animate={{ opacity: 1 }} 
            exit={{ opacity: 0 }} 
            className="command-backdrop"
            onClick={onClose}
          />
          <motion.div 
            initial={{ opacity: 0, scale: 0.95, y: -20 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.95, y: -20 }}
            className="command-palette glass-panel"
          >
            <div className="command-input-wrapper">
              <Search size={18} className="command-search-icon" />
              <input 
                autoFocus
                type="text" 
                placeholder="Type a command or search..."
                value={search}
                onChange={e => setSearch(e.target.value)}
              />
              <button className="command-close" onClick={onClose}><X size={16} /></button>
            </div>
            
            <div className="command-list">
              <div className="command-group-label tech-label">SUGGESTED ACTIONS</div>
              {filtered.map((cmd, idx) => (
                <button key={idx} className="command-item" onClick={onClose}>
                  {cmd.icon}
                  <span>{cmd.label}</span>
                </button>
              ))}
              {filtered.length === 0 && (
                <div className="command-empty tech-label">No commands found</div>
              )}
            </div>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}
