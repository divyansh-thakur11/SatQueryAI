import { Eye, BrainCircuit, ActivitySquare } from 'lucide-react';
import { motion } from 'framer-motion';

const containerVariants = {
  hidden: { opacity: 0 },
  visible: {
    opacity: 1,
    transition: {
      staggerChildren: 0.2
    }
  }
};

const itemVariants = {
  hidden: { opacity: 0, y: 30 },
  visible: {
    opacity: 1,
    y: 0,
    transition: { duration: 0.8, ease: [0.22, 1, 0.36, 1] }
  }
};

export default function FeatureSection() {
  return (
    <section className="feature-section">
      <motion.div 
        className="feature-header"
        initial="hidden"
        whileInView="visible"
        viewport={{ once: true, margin: "-100px" }}
        variants={containerVariants}
      >
        <motion.h2 variants={itemVariants}>ONE IMAGE.<br/>MANY QUESTIONS.</motion.h2>
        <motion.p variants={itemVariants}>SatQuery AI allows researchers, analysts, and developers to interact with remote-sensing imagery through natural language.</motion.p>
      </motion.div>

      <motion.div 
        className="feature-grid"
        initial="hidden"
        whileInView="visible"
        viewport={{ once: true, margin: "-100px" }}
        variants={containerVariants}
      >
        <motion.div className="feature-card glass-panel" variants={itemVariants}>
          <div className="feature-card-header">
            <span className="tech-label">01</span>
            <Eye size={20} className="feature-icon" />
          </div>
          <h3>VISION</h3>
          <p>Understand objects, land cover, infrastructure, vegetation, water and more.</p>
        </motion.div>

        <motion.div className="feature-card glass-panel" variants={itemVariants}>
          <div className="feature-card-header">
            <span className="tech-label">02</span>
            <BrainCircuit size={20} className="feature-icon" />
          </div>
          <h3>REASONING</h3>
          <p>Ask natural-language questions about spatial relationships and visual patterns.</p>
        </motion.div>

        <motion.div className="feature-card glass-panel" variants={itemVariants}>
          <div className="feature-card-header">
            <span className="tech-label">03</span>
            <ActivitySquare size={20} className="feature-icon" />
          </div>
          <h3>CHANGE</h3>
          <p>Compare imagery across time to identify meaningful environmental and urban changes.</p>
        </motion.div>
      </motion.div>
    </section>
  );
}
