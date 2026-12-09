const LABELS = {
  intent: "Intent", state: "State", route: "Route", action: "Action",
};

function Row({ k, children }) {
  if (children === null || children === undefined || children === "") return null;
  return (<><dt>{k}</dt><dd>{children}</dd></>);
}

// "Look inside the brain": the debug dict of one agent turn.
export default function TurnDetails({ debug }) {
  if (!debug) {
    return (
      <div className="details">
        <h2>Turn details</h2>
        <p className="muted small">Click an agent message to see what the agent was thinking: intent, route, slots, booking and timings.</p>
      </div>
    );
  }
  const slots = Object.entries(debug.slots || {}).filter(([, v]) => v !== null && v !== "" && typeof v !== "object");
  const t = debug.timings_ms || {};
  const conf = typeof debug.confidence === "number" ? debug.confidence : null;
  return (
    <div className="details">
      <h2>Turn details</h2>
      <dl className="kv">
        <Row k={LABELS.intent}>
          {debug.intent}
          {conf !== null && (
            <>
              <span className="muted"> · {Math.round(conf * 100)}%</span>
              <div className="bar"><div style={{ width: `${Math.round(conf * 100)}%` }} /></div>
            </>
          )}
        </Row>
        <Row k={LABELS.state}>{debug.state}</Row>
        <Row k={LABELS.route}><span className="pill blue">{debug.route}</span></Row>
        <Row k="Missing">{(debug.missing_slots || []).length ? debug.missing_slots.join(", ") : null}</Row>
        <Row k={LABELS.action}>{debug.action}</Row>
        <Row k="Tool calls">{(debug.tool_calls || []).length ? debug.tool_calls.join(", ") : null}</Row>
        <Row k="Pending">{debug.pending}</Row>
      </dl>

      {slots.length > 0 && (
        <div className="section" style={{ marginTop: 16 }}>
          <h3>Slots</h3>
          <table className="slots"><tbody>
            {slots.map(([k, v]) => (<tr key={k}><td>{k.replace(/_/g, " ")}</td><td>{String(v)}</td></tr>))}
          </tbody></table>
        </div>
      )}

      {debug.booking_ref && <div className="callout green">✓ Saved as {debug.booking_ref}</div>}
      {debug.error && <div className="callout red"><b>Error:</b> {debug.error}</div>}
      {(debug.guardrail_warnings || []).map((w, i) => (<div key={i} className="callout red">{w}</div>))}

      <div className="section" style={{ marginTop: 16 }}>
        <h3>Timings</h3>
        <div className="timing">
          {["nlu", "llm", "total"].map((k) => (
            <div key={k} className="card"><span className="caption">{k.toUpperCase()}</span><b>{t[k] ?? 0}<span className="caption"> ms</span></b></div>
          ))}
        </div>
      </div>
    </div>
  );
}
