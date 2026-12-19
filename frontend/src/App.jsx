import { useState, useEffect } from "react";
import Navbar from "./components/layout/Navbar";
import Footer from "./components/layout/Footer";
import CommandPalette from "./components/ui/CommandPalette";
import Home from "./pages/Home";
import Analysis from "./pages/Analysis";
import History from "./pages/History";
import Datasets from "./pages/Datasets";
import About from "./pages/About";
import useRoute from "./hooks/useRoute";
import { useProfile } from "./context/ProfileContext";
import OnboardingModal from "./components/ui/OnboardingModal";
import ProfileSettingsModal from "./components/ui/ProfileSettingsModal";

export default function App() {
  const [cmdOpen, setCmdOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const { path } = useRoute();
  const { profile, saveProfile, isLoaded } = useProfile();

  // Scroll to top when path changes
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [path]);

  const renderPage = () => {
    switch (path) {
      case "/analysis": return <Analysis />;
      case "/history": return <History />;
      case "/datasets": return <Datasets />;
      case "/about": return <About />;
      default: return <Home />;
    }
  };

  return (
    <div className="app-container">
      <Navbar onOpenCommandPalette={() => setCmdOpen(true)} currentPath={path} onOpenSettings={() => setSettingsOpen(true)} />
      
      <main className="main-content">
        {renderPage()}
      </main>

      <Footer />

      <CommandPalette isOpen={cmdOpen} onClose={() => setCmdOpen(false)} />

      {isLoaded && !profile && (
        <OnboardingModal onComplete={(p) => saveProfile(p)} onClose={() => {}} />
      )}

      {settingsOpen && profile && (
        <ProfileSettingsModal 
          currentProfile={profile} 
          onSave={(p) => { saveProfile(p); setSettingsOpen(false); }} 
          onClose={() => setSettingsOpen(false)} 
        />
      )}
    </div>
  );
}
