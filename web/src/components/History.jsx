import { useState } from "react";
import { api } from "../api.js";
import { fmtTime, usePolling } from "../hooks.js";
import Transcript from "./Transcript.jsx";
import TurnDetails from "./TurnDetails.jsx";

export default function History({ profileId, notify }) {
  const [sessions, setSessions] = useState(null);
  const [active, setActive] = useState(null);
  const [messages, setMessages] = useState([]);
  const [selected, setSelected] = useState(null);

  usePolling(async () => {
    const list = await api.sessions(profileId);
    setSessions(list.filter((s) => s.turns > 0));
  }, 5000, [profileId], (e) => notify(e.message, "error"));

  const open = async (id) => {
    setActive(id);
    setSelected(null);
    try {
      setMessages(await api.messages(id));
    } catch (e) {
      notify(e.message, "error");
    }
  };

  const lastAgent = (() => {
    for (let i = messages.length - 1; i >= 0; i--) if (messages[i].role === "agent" && messages[i].debug) return i;
    return null;
  })();
  const shown = selected ?? lastAgent;
  const debug = shown !== null ? messages[shown]?.debug : null;

  return (
    <div className="page">
      <div className="page-head">
        <h1>History</h1>
        <p>Past conversations for this business. Click a message to look inside it.</p>
      </div>
      {sessions === null ? (
        <div className="card"><div className="skeleton" /></div>
      ) : sessions.length === 0 ? (
        <div className="card empty"><h2>No conversations yet</h2><p className="muted">Talk to the agent on the Chat screen and it will show up here.</p></div>
      ) : (
        <div className={"history " + (active ? "" : "no-details")}>
          <div className="panel"><div className="scroll">
            {sessions.map((s) => (
              <button key={s.session_id} className={"session " + (active === s.session_id ? "active" : "")} onClick={() => open(s.session_id)}>
                <div className="caption">{fmtTime(s.started_at)} · {s.turns} {s.turns === 1 ? "turn" : "turns"}</div>
                <div className="last">{s.last_text}</div>
              </button>
            ))}
          </div></div>
          {active ? (
            <>
              <div className="panel"><Transcript messages={messages} selectedIndex={shown} onSelect={setSelected} autoScroll={false} /></div>
              <div className="panel"><TurnDetails debug={debug} /></div>
            </>
          ) : (
            <div className="panel"><div className="empty muted">Choose a conversation on the left.</div></div>
          )}
        </div>
      )}
    </div>
  );
}
