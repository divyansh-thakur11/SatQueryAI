import { motion } from 'framer-motion';
import { ArrowDown } from 'lucide-react';

export default function Hero() {
  const scrollToWorkspace = () => {
    document.getElementById('workspace')?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <section className="hero">
      <div className="hero-content">
        <motion.div 
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8 }}
          className="hero-text-container"
        >
          <div className="hero-eyebrow tech-label">
            MULTIMODAL VISION • GEOSPATIAL REASONING • CHANGE DETECTION
          </div>
          
          <h1 className="hero-title">
            ASK THE EARTH.<br/>
            <span className="text-gradient">GET AN ANSWER.</span>
          </h1>
          
          <p className="hero-subtitle">
            Ask questions about satellite imagery using natural language. 
            SatQuery AI combines computer vision, geospatial reasoning, 
            and multimodal AI to turn remote-sensing data into interpretable insights.
          </p>
          
          <div className="hero-actions">
            <button className="btn btn-primary btn-large" onClick={scrollToWorkspace}>
              [ START ANALYSIS ]
            </button>
            <button className="btn btn-secondary btn-large">
              [ EXPLORE DEMO ]
            </button>
          </div>
        </motion.div>
      </div>

      {/* Decorative scanning line effect is handled in CSS */}
      <div className="hero-scanner" />
      
      <button className="scroll-indicator" onClick={scrollToWorkspace}>
        <span className="tech-label">SCROLL</span>
        <ArrowDown size={16} />
      </button>
    </section>
  );
}
