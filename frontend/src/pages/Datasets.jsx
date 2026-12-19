import React from "react";
import { Database, Image as ImageIcon, Layout, Map } from "lucide-react";

export default function Datasets() {
  const datasets = [
    {
      name: "BigEarthNet.txt",
      modality: "Optical / SAR / Text",
      purpose: "Remote-Sensing Adaptation",
      description: "Our primary dataset for remote-sensing adaptation, containing co-registered Sentinel-1 SAR, Sentinel-2 multispectral imagery, and diverse text annotations.",
      icon: <Database className="w-6 h-6 text-blue-400" />
    },
    {
      name: "EuroSAT",
      modality: "Optical / Multispectral",
      purpose: "Land-Cover Classification",
      description: "A land use and land cover classification dataset based on Sentinel-2 satellite images. Used to train our local ResNet18 Specialist.",
      icon: <Map className="w-6 h-6 text-indigo-400" />
    },
    {
      name: "LEVIR-CD",
      modality: "Optical",
      purpose: "Change Detection",
      description: "A large-scale remote sensing building change detection dataset. Used to fine-tune our ChangeFormerV6 segmentation model.",
      icon: <Layers className="w-6 h-6 text-green-400" />
    },
    {
      name: "VRSBench & RSVQA",
      modality: "Optical",
      purpose: "Visual Question Answering & Grounding",
      description: "Comprehensive benchmarks used to evaluate single-image captioning, text-guided region grounding, and visual question answering.",
      icon: <ImageIcon className="w-6 h-6 text-purple-400" />
    },
    {
      name: "CDVQA",
      modality: "Optical",
      purpose: "Multitemporal Change VQA",
      description: "Used to evaluate multitemporal change-based visual question answering over bi-temporal image pairs.",
      icon: <Layout className="w-6 h-6 text-orange-400" />
    }
  ];

  return (
    <div className="flex flex-col items-center justify-center min-h-[calc(100vh-60px)] p-6 animate-fade-in">
      <div className="max-w-4xl w-full">
        <div className="flex items-center gap-3 mb-8">
          <Database className="w-8 h-8 text-accent-primary" />
          <h1 className="text-4xl font-bold tracking-tight">Datasets & Benchmarks</h1>
        </div>

        <p className="text-gray-400 mb-8 max-w-2xl text-lg">
          SatQuery AI utilizes specialized open-source datasets to train our local experts and benchmark our system. A general-purpose VLM cannot perform these tasks reliably without adaptation to remote-sensing imagery and sensor characteristics.
        </p>

        <div className="flex flex-col gap-6">
          {datasets.map((ds, idx) => (
            <div key={idx} className="glass-panel p-6 flex flex-col md:flex-row gap-6 items-start hover:border-accent-primary/50 transition-colors">
              <div className="bg-white/5 p-4 rounded-lg flex-shrink-0">
                {ds.icon}
              </div>
              <div className="flex-1">
                <h2 className="text-xl font-bold text-white mb-2">{ds.name}</h2>
                <div className="flex gap-4 mb-4 text-sm font-mono text-gray-400">
                  <span className="flex items-center gap-1"><Layout className="w-4 h-4" /> {ds.modality}</span>
                  <span>•</span>
                  <span>{ds.purpose}</span>
                </div>
                <p className="text-gray-300 leading-relaxed">
                  {ds.description}
                </p>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function Layers(props) {
  return (
    <svg
      {...props}
      xmlns="http://www.w3.org/2000/svg"
      width="24"
      height="24"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <polygon points="12 2 2 7 12 12 22 7 12 2" />
      <polyline points="2 12 12 17 22 12" />
      <polyline points="2 17 12 22 22 17" />
    </svg>
  );
}
