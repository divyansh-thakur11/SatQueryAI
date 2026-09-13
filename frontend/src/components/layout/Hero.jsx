import { Hero as UiHero } from "@/components/ui/hero-1";

export default function Hero() {
  const handleStartAnalysis = () => {
    window.history.pushState({}, '', '/analysis');
    window.dispatchEvent(new Event('pushstate'));
  };

  return (
    <UiHero 
      title={
        <>
          ASK THE EARTH.<br/>
          <span className="text-gradient">GET AN ANSWER.</span>
        </>
      }
      subtitle="Ask questions about satellite imagery using natural language. SatQuery AI combines computer vision, geospatial reasoning, and multimodal AI to turn remote-sensing data into interpretable insights."
      eyebrow="MULTIMODAL VISION • GEOSPATIAL REASONING • CHANGE DETECTION"
      ctaLabel="[ START ANALYSIS ]"
      onCtaClick={handleStartAnalysis}
    />
  );
}
