import { useState, useEffect } from "react";
import Navbar from "./components/layout/Navbar";
import Footer from "./components/layout/Footer";
import CommandPalette from "./components/ui/CommandPalette";
import Home from "./pages/Home";
import Analysis from "./pages/Analysis";
import useRoute from "./hooks/useRoute";

export default function App() {
  const [cmdOpen, setCmdOpen] = useState(false);
  const { path } = useRoute();

  // Scroll to top when path changes
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [path]);

  return (
    <div className="app-container">
      <Navbar onOpenCommandPalette={() => setCmdOpen(true)} currentPath={path} />
      
      <main className="main-content">
        {path === "/analysis" ? <Analysis /> : <Home />}
      </main>

      <Footer />

      <CommandPalette isOpen={cmdOpen} onClose={() => setCmdOpen(false)} />
    </div>
  );
}
