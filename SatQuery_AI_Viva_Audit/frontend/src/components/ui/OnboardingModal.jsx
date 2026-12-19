import React, { useState } from "react";
import { X } from "lucide-react";

export default function OnboardingModal({ onComplete, onClose }) {
  const [step, setStep] = useState(1);
  const [profile, setProfile] = useState({
    expertise_level: "beginner",
    preferred_detail: "simple",
    domain: "general",
  });

  const handleNext = () => {
    if (step < 3) setStep(step + 1);
    else onComplete(profile);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm">
      <div className="bg-slate-900 border border-slate-700 rounded-lg p-6 max-w-md w-full relative shadow-2xl">
        <button
          onClick={onClose}
          className="absolute top-4 right-4 text-slate-400 hover:text-white"
        >
          <X size={20} />
        </button>

        <h2 className="text-xl font-bold text-white mb-4">
          Welcome to SatQuery AI
        </h2>
        <p className="text-slate-300 mb-6 text-sm">
          Let's personalize your experience. The system will tailor its explanations to your background.
        </p>

        {step === 1 && (
          <div className="space-y-4">
            <h3 className="font-semibold text-accent">1. What is your experience with satellite imagery?</h3>
            <div className="flex flex-col gap-2">
              {[
                { id: "beginner", label: "Beginner - I'm new to it" },
                { id: "intermediate", label: "Intermediate - I understand the basics" },
                { id: "advanced", label: "Advanced - I work with it regularly" },
              ].map((opt) => (
                <label
                  key={opt.id}
                  className={`flex items-center p-3 border rounded cursor-pointer transition-colors ${
                    profile.expertise_level === opt.id
                      ? "border-accent bg-accent/10 text-white"
                      : "border-slate-700 text-slate-300 hover:border-slate-500"
                  }`}
                >
                  <input
                    type="radio"
                    name="expertise"
                    value={opt.id}
                    checked={profile.expertise_level === opt.id}
                    onChange={(e) => setProfile({ ...profile, expertise_level: e.target.value })}
                    className="mr-3"
                  />
                  {opt.label}
                </label>
              ))}
            </div>
          </div>
        )}

        {step === 2 && (
          <div className="space-y-4">
            <h3 className="font-semibold text-accent">2. How should SatQuery explain results?</h3>
            <div className="flex flex-col gap-2">
              {[
                { id: "simple", label: "Simple - Easy to understand" },
                { id: "balanced", label: "Balanced - Moderate technical detail" },
                { id: "technical", label: "Technical - Detailed analysis" },
              ].map((opt) => (
                <label
                  key={opt.id}
                  className={`flex items-center p-3 border rounded cursor-pointer transition-colors ${
                    profile.preferred_detail === opt.id
                      ? "border-accent bg-accent/10 text-white"
                      : "border-slate-700 text-slate-300 hover:border-slate-500"
                  }`}
                >
                  <input
                    type="radio"
                    name="detail"
                    value={opt.id}
                    checked={profile.preferred_detail === opt.id}
                    onChange={(e) => setProfile({ ...profile, preferred_detail: e.target.value })}
                    className="mr-3"
                  />
                  {opt.label}
                </label>
              ))}
            </div>
          </div>
        )}

        {step === 3 && (
          <div className="space-y-4">
            <h3 className="font-semibold text-accent">3. What is your primary domain?</h3>
            <select
              value={profile.domain}
              onChange={(e) => setProfile({ ...profile, domain: e.target.value })}
              className="w-full bg-slate-800 border border-slate-700 text-white rounded p-3"
            >
              <option value="general">General Exploration</option>
              <option value="agriculture">Agriculture</option>
              <option value="disaster_management">Disaster Management</option>
              <option value="urban_planning">Urban Planning</option>
              <option value="environment">Environmental Monitoring</option>
              <option value="research">Research</option>
            </select>
          </div>
        )}

        <div className="mt-8 flex justify-between">
          <button
            onClick={() => setStep(Math.max(1, step - 1))}
            className={`px-4 py-2 text-slate-300 hover:text-white ${step === 1 ? "invisible" : ""}`}
          >
            Back
          </button>
          <button
            onClick={handleNext}
            className="px-6 py-2 bg-accent text-white font-semibold rounded hover:bg-accent-hover transition-colors"
          >
            {step === 3 ? "Finish" : "Continue"}
          </button>
        </div>
      </div>
    </div>
  );
}
