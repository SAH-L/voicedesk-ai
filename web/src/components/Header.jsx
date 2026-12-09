import { useEffect, useRef, useState } from "react";
import { accentFor } from "../hooks.js";

const LLM_TEXT = {
  ok: ["green", "LLM ok"],
  no_key: ["amber", "No API key"],
  offline: ["amber", "LLM offline"],
};
const LLM_TIP = {
  ok: "Gemini is reachable.",
  no_key: "GEMINI_API_KEY is not set. The agent still works for the clinic and answers FAQs from the profile.",
  offline: "The last LLM call failed. FAQs are answered from the profile; bookings need the LLM.",
};

function Switcher({ profiles, active, onPick }) {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);
  useEffect(() => {
    const close = (e) => ref.current && !ref.current.contains(e.target) && setOpen(false);
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);
  const current = profiles.find((p) => p.id === active);
  return (
    <div className="switcher" ref={ref}>
      <button className="switcher-btn" onClick={() => setOpen((o) => !o)}>
        <span className="swatch" style={{ background: accentFor(active) }} />
        {current ? current.name : "Loading…"} ▾
      </button>
      {open && (
        <div className="menu">
          {profiles.map((p) => (
            <button
              key={p.id}
              className="menu-item"
              disabled={p.mode === "invalid"}
              onClick={() => { setOpen(false); if (p.id !== active) onPick(p.id); }}
            >
              <span className="swatch" style={{ background: accentFor(p.id) }} />
              <span className="grow">{p.name}</span>
              <span className="pill">{p.mode === "nlu" ? "NLU" : p.mode === "llm" ? "LLM" : "invalid"}</span>
              {p.id === active && <span className="pill blue">Active</span>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

export default function Header({ status, voice, profiles, onPick }) {
  const [tone, label] = LLM_TEXT[status?.llm] || ["", "LLM …"];
  const vstate = voice.running ? voice.state : "idle";
  return (
    <header className="header">
      <div className="brand"><span className="brand-mark">🎙</span>VoiceDesk</div>
      <Switcher profiles={profiles} active={status?.profile} onPick={onPick} />
      <div className="spacer" />
      <div className="status" title={LLM_TIP[status?.llm] || ""}>
        <span className={"dot " + tone} />{label}
      </div>
      <div className="status" title="Voice loop state">
        <span className={"dot " + (vstate === "idle" ? "" : vstate)} />Voice {vstate}
      </div>
    </header>
  );
}
