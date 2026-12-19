import React from "react";
import { Info, Cpu, Layers, Database, FileText, Settings } from "lucide-react";

export default function About() {
  return (
    <div className="flex flex-col items-center justify-center min-h-[calc(100vh-60px)] p-6 animate-fade-in">
      <div className="max-w-4xl w-full">
        <div className="flex items-center gap-3 mb-8">
          <Info className="w-8 h-8 text-accent-primary" />
          <h1 className="text-4xl font-bold tracking-tight">About SatQuery AI</h1>
        </div>
        
        <div className="glass-panel p-8 mb-8 relative overflow-hidden">
          <div className="absolute top-0 right-0 w-64 h-64 bg-accent-primary/5 rounded-full blur-3xl -translate-y-1/2 translate-x-1/2" />
          
          <h2 className="text-2xl font-semibold mb-4 text-white">The Problem</h2>
          <p className="text-gray-300 mb-6 text-lg leading-relaxed">
            Remote-sensing imagery is widely used for agricultural monitoring, disaster management, urban planning, and environmental analysis. However, most existing remote-sensing AI solutions are isolated applications requiring users to understand satellite-data characteristics, GIS workflows, and model selection. SatQuery AI bridges this gap, allowing non-expert users to obtain meaningful information from satellite imagery through simple natural-language queries.
          </p>

          <h2 className="text-2xl font-semibold mb-4 text-white">Agentic Orchestration</h2>
          <p className="text-gray-300 mb-6 text-lg leading-relaxed">
            A generic Vision-Language Model cannot reliably perform specialized geospatial tasks. The novelty of SatQuery AI lies in its agentic, query-driven framework. Instead of applying a single generic VLM, the system interprets the query, selects suitable remote-sensing specialist models, validates inputs, fuses their outputs, and returns an evidence-grounded response.
          </p>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mt-4 mb-8">
            <div className="bg-black/40 border border-white/10 p-5 rounded-lg flex flex-col gap-3">
              <Cpu className="w-6 h-6 text-blue-400" />
              <h3 className="font-semibold text-white">Agent Controller</h3>
              <p className="text-sm text-gray-400">Determines query intent and strictly routes the request to the correct specialist model.</p>
            </div>
            <div className="bg-black/40 border border-white/10 p-5 rounded-lg flex flex-col gap-3">
              <Layers className="w-6 h-6 text-green-400" />
              <h3 className="font-semibold text-white">Local Specialists</h3>
              <p className="text-sm text-gray-400">Uses PyTorch models fine-tuned on specialized remote-sensing datasets.</p>
            </div>
            <div className="bg-black/40 border border-white/10 p-5 rounded-lg flex flex-col gap-3">
              <Database className="w-6 h-6 text-purple-400" />
              <h3 className="font-semibold text-white">Gemini VQA Fallback</h3>
              <p className="text-sm text-gray-400">Acts as a generalized VLM for complex semantic queries when a specialist isn't required.</p>
            </div>
          </div>
        </div>

        <div className="glass-panel p-8 mb-8">
          <h2 className="text-2xl font-semibold mb-4 text-white">Defined Input Scope</h2>
          <ul className="list-disc list-inside text-gray-300 space-y-3 marker:text-accent-primary">
            <li><strong>Single image:</strong> One optical/multispectral or SAR image for VQA, captioning, and text-guided region grounding.</li>
            <li><strong>Cross-modal pair:</strong> Co-registered optical and SAR images for joint information extraction and analysis.</li>
            <li><strong>Bi-temporal pair:</strong> Two spatially corresponding images for change detection, description, and change-based VQA.</li>
          </ul>
        </div>

        <div className="glass-panel p-8">
          <h2 className="text-2xl font-semibold mb-6 text-white">Unique Selling Propositions (USPs)</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-black/40 border border-white/10 p-6 rounded-lg">
              <div className="flex items-center gap-3 mb-3">
                <FileText className="w-6 h-6 text-accent-secondary" />
                <h3 className="text-lg font-semibold text-white">Auditable Reporting</h3>
              </div>
              <p className="text-sm text-gray-400 leading-relaxed">
                Every analysis comes with a strict execution trace (detailing models used, execution times, and parameters) which can be instantly downloaded as a professional PDF or raw JSON report for enterprise auditability.
              </p>
            </div>
            <div className="bg-black/40 border border-white/10 p-6 rounded-lg">
              <div className="flex items-center gap-3 mb-3">
                <Settings className="w-6 h-6 text-accent-secondary" />
                <h3 className="text-lg font-semibold text-white">User Preferences</h3>
              </div>
              <p className="text-sm text-gray-400 leading-relaxed">
                SatQuery AI supports customizable profile settings, allowing users to adapt the system’s behavior, specify preferred analysis modalities, and tailor the experience directly to their workflow needs.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
