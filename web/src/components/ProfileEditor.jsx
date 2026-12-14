import { useState } from "react";
import { api } from "../api.js";

const DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];
const MODES = {
  hybrid: "Hybrid (trained DeBERTa model + Gemini)",
  nlu: "Trained DeBERTa model only",
  llm: "Gemini only",
};

// Blank rows are fine while editing; they are dropped on save.
const tidy = (p) => {
  const list = (xs) => (xs || []).map((x) => x.trim()).filter(Boolean);
  return {
    ...p,
    greetings: list(p.greetings),
    goodbyes: list(p.goodbyes),
    facts: list(p.facts),
    faqs: (p.faqs || []).filter((f) => f.q.trim() || f.a.trim()),
  };
};
// The form needs these to render; anything else is checked by the server.
const formProblem = (p) =>
  !p || typeof p !== "object" || Array.isArray(p) ? "must be an object"
    : !p.hours || !Array.isArray(p.hours.days) ? "hours.days is missing"
      : ["greetings", "goodbyes", "facts", "faqs", "catalog"].find((k) => p[k] && !Array.isArray(p[k]))
        ? "lists must be lists" : null;

const Field = ({ label, children, wide }) => (
  <label className={"field " + (wide ? "wide" : "")}><span>{label}</span>{children}</label>
);

export default function ProfileEditor({ initial, onClose, onSaved, notify }) {
  const [draft, setDraft] = useState(initial);
  const [tab, setTab] = useState("form");
  const [raw, setRaw] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  const set = (patch) => setDraft((d) => ({ ...d, ...patch }));
  const setHours = (patch) => set({ hours: { ...draft.hours, ...patch } });
  const text = (k) => (
    <input type="text" value={draft[k] ?? ""} onChange={(e) => set({ [k]: e.target.value })} />
  );

  const switchTab = (t) => {
    if (t === tab) return;
    setError("");
    if (t === "raw" && tab === "form") setRaw(JSON.stringify(draft, null, 2));
    if (t === "form" && tab === "raw") {
      try {
        const parsed = JSON.parse(raw);
        const problem = formProblem(parsed);
        if (problem) throw new Error(problem);
        setDraft(parsed);
      } catch (e) {
        setError("Raw JSON is not valid: " + e.message);
        return;
      }
    }
    setTab(t);
  };

  const save = async () => {
    setError("");
    let data = tidy(draft);
    if (tab === "raw") {
      try {
        data = JSON.parse(raw);
      } catch (e) {
        setError("Raw JSON is not valid: " + e.message);
        return;
      }
    }
    setSaving(true);
    try {
      await api.saveProfile(initial.id, data);
      notify("Saved. New conversations use it.");
      onSaved();
    } catch (e) {
      setError(e.message);
    } finally {
      setSaving(false);
    }
  };

  const updList = (key, i, value) => set({ [key]: draft[key].map((x, j) => (j === i ? value : x)) });
  const rmList = (key, i) => set({ [key]: draft[key].filter((_, j) => j !== i) });
  const catalog = draft.catalog || [];
  const updCat = (i, patch) => set({ catalog: catalog.map((c, j) => (j === i ? { ...c, ...patch } : c)) });

  return (
    <div className="page">
      <div className="page-head">
        <button className="btn" onClick={onClose}>← Back to profiles</button>
        <h1 style={{ marginTop: 8 }}>{initial.name}</h1>
        <p>Mode: {MODES[initial.mode] || initial.mode} · id: {initial.id}</p>
      </div>

      <div className="tabs">
        <button className={"tab " + (tab === "form" ? "active" : "")} onClick={() => switchTab("form")}>Form</button>
        <button className={"tab " + (tab === "raw" ? "active" : "")} onClick={() => switchTab("raw")}>Raw JSON</button>
      </div>
      {error && <div className="form-error">{error}</div>}

      {tab === "raw" ? (
        <textarea className="mono" value={raw} onChange={(e) => setRaw(e.target.value)} spellCheck={false} />
      ) : (
        <>
          <div className="card section">
            <h3>Basics</h3>
            <div className="form-grid">
              <Field label="Business name">{text("name")}</Field>
              <Field label="Agent name">{text("agent_name")}</Field>
              <Field label="Role">{text("role")}</Field>
              <Field label="Phone">{text("phone")}</Field>
              <Field label="Address" wide>{text("address")}</Field>
              <Field label="Description" wide>{text("description")}</Field>
            </div>
          </div>

          <div className="card section">
            <h3>Hours</h3>
            <div className="form-grid">
              <Field label="Opens (hour, 0–23)">
                <input type="number" value={draft.hours.open} onChange={(e) => setHours({ open: Number(e.target.value) })} />
              </Field>
              <Field label="Closes (hour, 1–24)">
                <input type="number" value={draft.hours.close} onChange={(e) => setHours({ close: Number(e.target.value) })} />
              </Field>
              <Field label="Open days" wide>
                <div className="days">
                  {DAYS.map((d) => (
                    <label key={d}>
                      <input
                        type="checkbox"
                        checked={draft.hours.days.includes(d)}
                        onChange={(e) => setHours({ days: DAYS.filter((x) => (x === d ? e.target.checked : draft.hours.days.includes(x))) })}
                      />
                      {d}
                    </label>
                  ))}
                </div>
              </Field>
            </div>
          </div>

          <div className="card section">
            <h3>Greetings &amp; goodbyes</h3>
            <p className="caption" style={{ marginTop: -8 }}>One per line. {"{name}"} and {"{agent_name}"} are filled in.</p>
            <div className="form-grid">
              <Field label="Greetings">
                <textarea value={(draft.greetings || []).join("\n")} onChange={(e) => set({ greetings: e.target.value.split("\n") })} />
              </Field>
              <Field label="Goodbyes">
                <textarea value={(draft.goodbyes || []).join("\n")} onChange={(e) => set({ goodbyes: e.target.value.split("\n") })} />
              </Field>
            </div>
          </div>

          <div className="card section">
            <h3>Facts</h3>
            {(draft.facts || []).map((f, i) => (
              <div className="list-row" key={i}>
                <input className="grow" type="text" value={f} onChange={(e) => updList("facts", i, e.target.value)} />
                <button className="btn danger" onClick={() => rmList("facts", i)}>Remove</button>
              </div>
            ))}
            <button className="btn ghost" onClick={() => set({ facts: [...(draft.facts || []), ""] })}>+ Add fact</button>
          </div>

          <div className="card section">
            <h3>FAQs</h3>
            {(draft.faqs || []).map((f, i) => (
              <div className="faq-row" key={i}>
                <input type="text" placeholder="Question" value={f.q} onChange={(e) => updList("faqs", i, { ...f, q: e.target.value })} />
                <input type="text" placeholder="Answer" value={f.a} onChange={(e) => updList("faqs", i, { ...f, a: e.target.value })} />
                <button className="btn danger" onClick={() => rmList("faqs", i)}>Remove</button>
              </div>
            ))}
            <button className="btn ghost" onClick={() => set({ faqs: [...(draft.faqs || []), { q: "", a: "" }] })}>+ Add FAQ</button>
          </div>

          <div className="card section">
            <h3>Catalog</h3>
            <div className="cat-row cat-head"><span>Type</span><span>Id</span><span>Name</span><span>Details</span><span>Aliases (comma separated)</span><span /></div>
            {catalog.map((c, i) => (
              <div className="cat-row" key={i}>
                <input type="text" value={c.type} onChange={(e) => updCat(i, { type: e.target.value })} />
                <input type="text" value={c.id} onChange={(e) => updCat(i, { id: e.target.value })} />
                <input type="text" value={c.name} onChange={(e) => updCat(i, { name: e.target.value })} />
                <input type="text" value={c.details || ""} onChange={(e) => updCat(i, { details: e.target.value })} />
                <input
                  type="text"
                  key={`${i}:${(c.aliases || []).join(",")}`}
                  defaultValue={(c.aliases || []).join(", ")}
                  onBlur={(e) => updCat(i, { aliases: e.target.value.split(",").map((a) => a.trim()).filter(Boolean) })}
                />
                <button className="btn danger" onClick={() => set({ catalog: catalog.filter((_, j) => j !== i) })}>Remove</button>
              </div>
            ))}
            <button
              className="btn ghost"
              onClick={() => set({ catalog: [...catalog, { type: catalog[0]?.type || "service", id: `NEW_${String(catalog.length + 1).padStart(3, "0")}`, name: "", details: "", aliases: [] }] })}
            >+ Add item</button>
          </div>
        </>
      )}

      <div className="savebar">
        <button className="btn primary big" disabled={saving} onClick={save}>{saving ? "Saving…" : "Save profile"}</button>
        <button className="btn" onClick={onClose}>Cancel</button>
        <span className="caption">Help lines and booking fields can be edited in Raw JSON.</span>
      </div>
    </div>
  );
}
