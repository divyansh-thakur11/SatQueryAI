import React from "react";
import { History as HistoryIcon, ArrowRight } from "lucide-react";

export default function History() {
  return (
    <div className="flex flex-col items-center justify-center min-h-[calc(100vh-60px)] p-6 animate-fade-in text-center">
      <div className="glass-panel max-w-2xl w-full p-12 flex flex-col items-center relative overflow-hidden">
        {/* Glow effect */}
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-64 h-64 bg-accent-primary/10 rounded-full blur-3xl" />
        
        <div className="relative z-10 flex flex-col items-center">
          <div className="w-16 h-16 bg-white/5 border border-white/10 rounded-2xl flex items-center justify-center mb-6 text-gray-400">
            <HistoryIcon className="w-8 h-8" />
          </div>
          
          <h1 className="text-3xl font-bold tracking-tight text-white mb-4">Analysis History</h1>
          
          <p className="text-gray-400 text-lg max-w-lg mb-8">
            Currently, SatQuery AI does not use a persistent database. All analysis history is stored in memory and is cleared when you refresh the page or navigate away from the workspace.
          </p>

          <a 
            href="/analysis"
            onClick={(e) => {
              e.preventDefault();
              window.history.pushState({}, '', '/analysis');
              window.dispatchEvent(new Event('pushstate'));
            }}
            className="flex items-center gap-2 px-6 py-3 bg-white text-black hover:bg-gray-200 transition-colors rounded-md font-medium"
          >
            Start a new Analysis <ArrowRight className="w-4 h-4" />
          </a>
        </div>
      </div>
    </div>
  );
}
