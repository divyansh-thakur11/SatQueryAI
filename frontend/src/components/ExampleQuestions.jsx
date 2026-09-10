/**
 * ExampleQuestions.jsx — Clickable query suggestion chips.
 */

const EXAMPLES = [
  { emoji: "🛰️", text: "Show me the changed areas between these two images." },
  { emoji: "🏗️", text: "Detect building changes between these temporal images." },
  { emoji: "🌍", text: "Describe this area" },
  { emoji: "🏙️", text: "Is this area urban or rural?" },
  { emoji: "🌾", text: "What land-use patterns can you identify?" },
  { emoji: "🌲", text: "What vegetation types are present?" },
  { emoji: "🛣️", text: "Describe the road network" },
  { emoji: "💧", text: "Are there any water bodies visible?" },
];

/**
 * @param {{ onSelect: (q: string) => void, disabled: boolean }} props
 */
export default function ExampleQuestions({ onSelect, disabled }) {
  return (
    <div>
      <div className="query-history-label">
        <span>💡</span> Example questions — click to use
      </div>
      <div className="example-questions" role="list">
        {EXAMPLES.map(({ emoji, text }) => (
          <button
            key={text}
            className="example-chip"
            role="listitem"
            disabled={disabled}
            onClick={() => onSelect(text)}
            title={text}
            id={`example-${text.replace(/\s+/g, "-").toLowerCase()}`}
          >
            {emoji} {text}
          </button>
        ))}
      </div>
    </div>
  );
}
