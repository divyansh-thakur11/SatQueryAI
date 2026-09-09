/**
 * Header.jsx — Fixed top navigation bar.
 *
 * Shows the active vision provider + model name fetched from /health.
 * Visual distinction: green dot = real provider, amber dot = mock.
 */
import { useEffect, useState } from "react";
import { checkHealth } from "../api/client";

export default function Header() {
  const [health, setHealth] = useState(null); // { provider, model } | null

  useEffect(() => {
    checkHealth()
      .then((h) => setHealth({ provider: h.provider || "unknown", model: h.model || "" }))
      .catch(() => setHealth({ provider: "offline", model: "" }));
  }, []);

  const isMock = health?.provider === "mock";
  const isOffline = health?.provider === "offline";
  const dotColor = isOffline
    ? "var(--accent-error)"
    : isMock
    ? "var(--accent-warning)"
    : "var(--accent-success)";

  const dotTitle = isOffline
    ? "Backend unreachable"
    : isMock
    ? "Mock provider active — responses are NOT based on the image"
    : "Real AI provider active";

  return (
    <header className="app-header" role="banner">
      <div className="header-brand">
        <div className="header-logo" aria-hidden="true">🛰️</div>
        <div>
          <div className="header-title">SatQuery AI</div>
          <div className="header-subtitle">Interactive Remote-Sensing Intelligence</div>
        </div>
      </div>

      <div className="header-status" role="status" aria-live="polite">
        <span
          className="status-dot"
          aria-hidden="true"
          title={dotTitle}
          style={{ background: dotColor, boxShadow: `0 0 8px ${dotColor}` }}
        />
        {health ? (
          <>
            {isMock ? "🔶 Mock" : isOffline ? "Backend offline" : "🤖 Gemini"}
            {health.model && !isMock && !isOffline && (
              <strong style={{ color: "var(--text-accent)", marginLeft: "0.3rem" }}>
                · {health.model}
              </strong>
            )}
          </>
        ) : (
          "Connecting…"
        )}
      </div>
    </header>
  );
}
