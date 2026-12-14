import { useRef, useState } from "react";
import { api } from "../api.js";
import { fmtTime, usePolling } from "../hooks.js";

const details = (n) =>
  [n?.doctor, n?.nights && `${n.nights} ${n.nights === 1 ? "night" : "nights"}`,
    n?.guests && `${n.guests} ${n.guests === 1 ? "guest" : "guests"}`, n?.notes].filter(Boolean).join(", ");

export default function Bookings({ profileId, label, notify }) {
  const [rows, setRows] = useState(null);
  const [status, setStatus] = useState("");
  const [fresh, setFresh] = useState(new Set());
  const [confirm, setConfirm] = useState(null);
  const seen = useRef(null);

  usePolling(async () => {
    const data = await api.bookings(status);
    const refs = new Set(data.map((b) => b.ref));
    if (seen.current && seen.current.profile === profileId) {
      const added = data.filter((b) => !seen.current.refs.has(b.ref)).map((b) => b.ref);
      if (added.length) {
        setFresh((f) => new Set([...f, ...added]));
        setTimeout(() => setFresh((f) => new Set([...f].filter((r) => !added.includes(r)))), 3000);
      }
    }
    seen.current = { profile: profileId, refs };
    setRows(data);
  }, 3000, [status, profileId], (e) => notify(e.message, "error"));

  const cancel = async () => {
    const ref = confirm;
    setConfirm(null);
    try {
      await api.cancelBooking(ref);
      notify(`Cancelled ${ref}.`);
      setRows((await api.bookings(status)) || []);
    } catch (e) {
      notify(e.message, "error");
    }
  };

  return (
    <div className="page">
      <div className="page-head">
        <h1>Bookings</h1>
        <p>Everything the agent has saved for this business. New rows appear live.</p>
      </div>
      <div className="toolbar">
        <select style={{ width: 180 }} value={status} onChange={(e) => { setStatus(e.target.value); setRows(null); }}>
          <option value="">All statuses</option>
          <option value="active">Active</option>
          <option value="cancelled">Cancelled</option>
        </select>
      </div>

      {rows === null ? (
        <div className="card"><div className="skeleton" style={{ marginBottom: 12 }} /><div className="skeleton" style={{ marginBottom: 12 }} /><div className="skeleton" /></div>
      ) : rows.length === 0 ? (
        <div className="card empty">
          <h2>No bookings yet</h2>
          <p className="muted">Try saying: “I’d like to book a {label || "booking"}.”</p>
        </div>
      ) : (
        <div className="table-wrap">
          <table className="data">
            <thead><tr>
              <th>Ref</th><th>Name</th><th>Item</th><th>Details</th><th>Date</th><th>Time</th><th>Phone</th><th>Status</th><th>Created</th><th />
            </tr></thead>
            <tbody>
              {rows.map((b) => (
                <tr key={b.ref} className={fresh.has(b.ref) ? "fresh" : ""}>
                  <td><b>{b.ref}</b></td>
                  <td>{b.name}</td>
                  <td>{b.item}</td>
                  <td className="small">{details(b.notes) || "—"}</td>
                  <td>{b.date}</td>
                  <td>{b.time}</td>
                  <td>{b.phone || "—"}</td>
                  <td><span className={"pill " + (b.status === "active" ? "green" : "")}>{b.status}</span></td>
                  <td className="muted small">{fmtTime(b.created_at)}</td>
                  <td>{b.status === "active" && <button className="btn danger" onClick={() => setConfirm(b.ref)}>Cancel</button>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {confirm && (
        <div className="modal-bg" onClick={() => setConfirm(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <h2>Cancel {confirm}?</h2>
            <p className="muted">The booking will be marked as cancelled. This can’t be undone from here.</p>
            <div className="row-btns">
              <button className="btn" onClick={() => setConfirm(null)}>Keep it</button>
              <button className="btn primary" onClick={cancel}>Cancel booking</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
