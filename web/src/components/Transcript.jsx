import { useEffect, useRef } from "react";

const MicIcon = () => (
  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
    <rect x="9" y="3" width="6" height="12" rx="3" /><path d="M5 11a7 7 0 0 0 14 0M12 18v3" />
  </svg>
);

function Chips({ debug }) {
  if (!debug) return null;
  return (
    <div className="chips">
      {debug.nlu?.intent && <span className="pill" title="Intent from the trained model">{debug.nlu.intent.replace(/_/g, " ")}</span>}
      {debug.route && <span className="pill">{debug.route}</span>}
      {debug.booking_ref && <span className="pill green pop">✓ {debug.booking_ref}</span>}
      {debug.error && <span className={"pill " + (debug.route === "fallback" ? "" : "red")}>{debug.route === "fallback" ? "Gemini offline" : "error"}</span>}
    </div>
  );
}

// Shared by Chat and History. `selectedIndex` is an index into `messages`.
export default function Transcript({ messages, selectedIndex, onSelect, waiting, autoScroll = true }) {
  const end = useRef(null);
  useEffect(() => {
    if (autoScroll) end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, waiting, autoScroll]);

  return (
    <div className="messages">
      {messages.map((m, i) => {
        if (m.role === "divider") return <div key={i} className="divider">{m.text}</div>;
        const agent = m.role === "agent";
        return (
          <div key={i} className={`row ${agent ? "agent" : "user"} ${selectedIndex === i ? "selected" : ""}`}>
            <div className="who">
              {agent ? "Agent" : "You"}
              {m.voice && <MicIcon />}
            </div>
            {m.filler && <div className="filler">{m.filler}</div>}
            <div className="bubble" onClick={() => agent && onSelect?.(i)}>{m.text}</div>
            {agent && <Chips debug={m.debug} />}
          </div>
        );
      })}
      {waiting && (
        <div className="row agent">
          <div className="bubble typing"><i /><i /><i /></div>
        </div>
      )}
      <div ref={end} />
    </div>
  );
}
