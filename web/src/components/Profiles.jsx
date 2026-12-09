import { useState } from "react";
import { api } from "../api.js";
import { accentFor, usePolling } from "../hooks.js";
import ProfileEditor from "./ProfileEditor.jsx";

export default function Profiles({ activeId, onActivate, onSaved, notify }) {
  const [items, setItems] = useState(null);
  const [editing, setEditing] = useState(null);
  const [tick, setTick] = useState(0);

  usePolling(async () => {
    const list = await api.profiles();
    const full = await Promise.all(list.map((p) => (p.mode === "invalid" ? p : api.profile(p.id).then((d) => ({ ...p, detail: d })))));
    setItems(full);
  }, 10000, [tick, activeId], (e) => notify(e.message, "error"));

  if (editing) {
    return (
      <ProfileEditor
        initial={editing}
        notify={notify}
        onClose={() => setEditing(null)}
        onSaved={() => { setEditing(null); setTick((t) => t + 1); onSaved(editing.id); }}
      />
    );
  }

  return (
    <div className="page">
      <div className="page-head">
        <h1>Profiles</h1>
        <p>Each profile is one business. Edit its facts and the agent answers differently from the next conversation.</p>
      </div>
      {items === null ? (
        <div className="card"><div className="skeleton" /></div>
      ) : (
        <div className="grid">
          {items.map((p) => {
            const d = p.detail;
            const dark = p.id === "college";
            return (
              <div className="card pcard" key={p.id}>
                <div className={"band " + (dark ? "dark" : "")} style={{ background: accentFor(p.id) }}>
                  <h2>{p.name}</h2>
                  <span className="pill" style={{ marginTop: 8, background: "rgba(255,255,255,0.7)", color: "#000" }}>{p.mode === "nlu" ? "NLU" : p.mode === "llm" ? "LLM" : "invalid"}</span>
                  {p.id === activeId && <span className="pill blue" style={{ marginLeft: 6 }}>Active</span>}
                </div>
                <div className="body-in">
                  <p className="muted" style={{ margin: 0 }}>{p.description}</p>
                  {d && (
                    <div className="stats">
                      <span className="pill">{d.facts.length} facts</span>
                      <span className="pill">{d.faqs.length} FAQs</span>
                      <span className="pill">{d.catalog.length} catalog items</span>
                    </div>
                  )}
                  <div className="actions">
                    {p.id !== activeId && p.mode !== "invalid" && <button className="btn ghost" onClick={() => onActivate(p.id)}>Activate</button>}
                    <button className="btn outline" disabled={!d} onClick={() => setEditing(d)}>Edit</button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
