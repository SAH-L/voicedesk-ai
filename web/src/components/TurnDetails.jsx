const pretty = (s) => String(s).replace(/_/g, " ");
const pct = (x) => `${Math.round(x * 100)}%`;

const ROUTES = {
  hybrid: "Gemini decided, using the model's analysis",
  fallback: "Gemini unavailable: trained model answered alone",
  direct: "Handled by code (no Gemini call)",
  escalate: "Emergency rule (no Gemini call)",
  llm: "Gemini decided",
};

function Row({ k, children }) {
  if (children === null || children === undefined || children === "") return null;
  return (<><dt>{k}</dt><dd>{children}</dd></>);
}

const Stage = ({ n, title, hint, children }) => (
  <div className="stage">
    <div className="stage-head"><span className="stage-n">{n}</span><h3>{title}</h3></div>
    {hint && <p className="caption stage-hint">{hint}</p>}
    {children}
  </div>
);

const Confidence = ({ value }) => (
  <>
    <span className="muted"> · {pct(value)}</span>
    <div className="bar"><div style={{ width: pct(value) }} /></div>
  </>
);

function SlotTable({ slots }) {
  return (
    <table className="slots"><tbody>
      {slots.map(([k, v, c]) => (
        <tr key={k}><td>{pretty(k)}</td><td>{String(v)}{typeof c === "number" && <span className="muted"> · {pct(c)}</span>}</td></tr>
      ))}
    </tbody></table>
  );
}

// "Look inside the brain": the debug dict of one agent turn, stage by stage.
export default function TurnDetails({ debug }) {
  if (!debug) {
    return (
      <div className="details">
        <h2>Inside the brain</h2>
        <p className="muted small">Click an agent message to see how it was decided: intent, slots, dialogue state, Gemini's decision and timings.</p>
      </div>
    );
  }
  const t = debug.timings_ms || {};
  const nlu = debug.nlu
    || (typeof debug.confidence === "number" ? { intent: debug.intent, confidence: debug.confidence, slots: null } : null);
  const collected = Object.entries(debug.slots || {}).filter(([, v]) => v !== null && v !== "" && typeof v !== "object");
  const missing = debug.missing_slots || [];
  const task = debug.task ?? debug.pending;
  let n = 0;
  return (
    <div className="details">
      <h2>Inside the brain</h2>

      {nlu && (
        <Stage n={++n} title="Understand" hint="Our fine-tuned DeBERTa: intent + slots in one pass">
          <dl className="kv">
            <Row k="Intent">{pretty(nlu.intent)}{typeof nlu.confidence === "number" && <Confidence value={nlu.confidence} />}</Row>
          </dl>
          {nlu.slots && (nlu.slots.length
            ? <SlotTable slots={nlu.slots.map((s) => [s.slot, s.value, s.confidence])} />
            : <p className="caption">No slots in this message.</p>)}
        </Stage>
      )}

      <Stage n={++n} title="Dialogue state" hint="What has been collected so far">
        <dl className="kv">
          <Row k="State"><span className="pill">{debug.state}</span></Row>
          <Row k="Task">{task ? pretty(task) : null}</Row>
          <Row k="Missing">{missing.length ? missing.map(pretty).join(", ") : null}</Row>
        </dl>
        {collected.length > 0 && <SlotTable slots={collected} />}
      </Stage>

      <Stage n={++n} title="Decide">
        <dl className="kv">
          <Row k="Route"><span className="pill blue">{debug.route}</span></Row>
          <Row k="Tools">{(debug.tool_calls || []).length ? debug.tool_calls.map(pretty).join(", ") : null}</Row>
          <Row k="Action">{debug.action ? pretty(debug.action) : null}</Row>
        </dl>
        {ROUTES[debug.route] && <p className="caption">{ROUTES[debug.route]}</p>}
      </Stage>

      {debug.booking_ref && <div className="callout green">✓ Saved as {debug.booking_ref}</div>}
      {debug.error && (
        <div className="callout red">
          <b>{debug.route === "fallback" ? "Gemini unavailable: " : "Error: "}</b>{String(debug.error).slice(0, 160)}
        </div>
      )}
      {(debug.guardrail_warnings || []).map((w, i) => (<div key={i} className="callout red">{w}</div>))}

      <div className="section" style={{ marginTop: 16 }}>
        <h3>Timings</h3>
        <div className="timing">
          {[["nlu", "DeBERTa"], ["llm", "Gemini"], ["total", "Total"]].map(([k, label]) => (
            <div key={k} className="card"><span className="caption">{label}</span><b>{t[k] ?? 0}<span className="caption"> ms</span></b></div>
          ))}
        </div>
      </div>
    </div>
  );
}
