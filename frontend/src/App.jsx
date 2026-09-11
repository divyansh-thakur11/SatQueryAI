import { useState } from "react";
import Navbar from "./components/layout/Navbar";
import Hero from "./components/layout/Hero";
import Footer from "./components/layout/Footer";
import Workspace from "./components/workspace/Workspace";
import FeatureSection from "./components/home/FeatureSection";
import CommandPalette from "./components/ui/CommandPalette";

export default function App() {
  const [cmdOpen, setCmdOpen] = useState(false);

  return (
    <div className="app-container">
      <Navbar onOpenCommandPalette={() => setCmdOpen(true)} />
      
      <main className="main-content">
        <Hero />
        <Workspace />
        <FeatureSection />
      </main>

      <Footer />

      <CommandPalette isOpen={cmdOpen} onClose={() => setCmdOpen(false)} />
    </div>
  );
}
