import React, { useState } from "react";
import { X, Save } from "lucide-react";

export default function ProfileSettingsModal({ currentProfile, onSave, onClose }) {
  const [profile, setProfile] = useState(currentProfile || {
    expertise_level: "intermediate",
    preferred_detail: "balanced",
    domain: "general"
  });

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm">
      <div className="bg-slate-900 border border-slate-700 rounded-lg p-6 max-w-md w-full relative shadow-2xl">
        <button
          onClick={onClose}
          className="absolute top-4 right-4 text-slate-400 hover:text-white"
        >
          <X size={20} />
        </button>

        <h2 className="text-xl font-bold text-white mb-6">
          SatQuery AI Preferences
        </h2>

        <div className="space-y-6">
          <div>
            <span className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-2 block">Explanation Level</span>
            <div className="flex flex-col gap-2">
              {[
                { id: "beginner", label: "Beginner" },
                { id: "intermediate", label: "Intermediate" },
                { id: "advanced", label: "Advanced" },
              ].map((opt) => (
                <label key={opt.id} className="flex items-center text-slate-300">
                  <input
                    type="radio"
                    name="set_expertise"
                    value={opt.id}
                    checked={profile.expertise_level === opt.id}
                    onChange={(e) => setProfile({ ...profile, expertise_level: e.target.value })}
                    className="mr-2"
                  />
                  {opt.label}
                </label>
              ))}
            </div>
          </div>

          <div>
            <span className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-2 block">Detail Preference</span>
            <div className="flex flex-col gap-2">
              {[
                { id: "simple", label: "Simple" },
                { id: "balanced", label: "Balanced" },
                { id: "technical", label: "Technical" },
              ].map((opt) => (
                <label key={opt.id} className="flex items-center text-slate-300">
                  <input
                    type="radio"
                    name="set_detail"
                    value={opt.id}
                    checked={profile.preferred_detail === opt.id}
                    onChange={(e) => setProfile({ ...profile, preferred_detail: e.target.value })}
                    className="mr-2"
                  />
                  {opt.label}
                </label>
              ))}
            </div>
          </div>

          <div>
            <span className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-2 block">Domain</span>
            <select
              value={profile.domain}
              onChange={(e) => setProfile({ ...profile, domain: e.target.value })}
              className="w-full bg-slate-800 border border-slate-700 text-white rounded p-2"
            >
              <option value="general">General</option>
              <option value="agriculture">Agriculture</option>
              <option value="disaster_management">Disaster Management</option>
              <option value="urban_planning">Urban Planning</option>
              <option value="environment">Environmental Monitoring</option>
              <option value="research">Research</option>
            </select>
          </div>
        </div>

        <div className="mt-8 flex justify-end gap-3">
          <button
            onClick={onClose}
            className="px-4 py-2 text-slate-300 hover:text-white"
          >
            Cancel
          </button>
          <button
            onClick={() => onSave(profile)}
            className="px-4 py-2 bg-accent text-white font-semibold rounded hover:bg-accent-hover transition-colors flex items-center gap-2"
          >
            <Save size={16} /> Save Preferences
          </button>
        </div>
      </div>
    </div>
  );
}
