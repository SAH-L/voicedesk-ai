import { useState } from "react";
import Transcript from "./Transcript.jsx";
import TurnDetails from "./TurnDetails.jsx";

const STATE_TEXT = { loading: "Loading speech models…", listening: "Listening…", thinking: "Thinking…", speaking: "Speaking…", idle: "Starting…" };

export default function Chat({ chat, voice, onVoiceToggle, voiceBusy }) {
  const [text, setText] = useState("");
  const [showDetails, setShowDetails] = useState(true);
  const { messages, selected, setSelected, waiting, ended } = chat;

  const lastAgent = (() => {
    for (let i = messages.length - 1; i >= 0; i--) if (messages[i].role === "agent" && messages[i].debug) return i;
    return null;
  })();
  const shown = selected ?? lastAgent;
  const debug = shown !== null ? messages[shown]?.debug : null;

  const submit = () => {
    const t = text.trim();
    if (!t || waiting || voice.running) return;
    setText("");
    chat.send(t);
  };

  return (
    <div className={"chat " + (showDetails ? "" : "no-details")}>
      <div className="chat-col">
        <div className="chat-top">
          <h2 className="grow">Conversation</h2>
          <button className="btn" onClick={() => setShowDetails((v) => !v)}>
            {showDetails ? "Hide details" : "Show details"}
          </button>
        </div>

        <Transcript messages={messages} selectedIndex={shown} onSelect={setSelected} waiting={waiting} />

        {ended && (
          <div className="divider" style={{ padding: "0 32px" }}>
            Conversation ended
            <button className="btn ghost" onClick={chat.reset}>Start new</button>
          </div>
        )}

        <div className="composer">
          <div className="composer-row">
            <input
              type="text"
              placeholder={voice.running ? "Voice is running" : "Type a message…"}
              title={voice.running ? "Voice is running" : undefined}
              value={text}
              disabled={waiting || voice.running}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && submit()}
              autoFocus
            />
            <button className="btn primary big" disabled={!text.trim() || waiting || voice.running} onClick={submit}>Send</button>
          </div>
          <div className="composer-actions">
            <button className="btn ghost" disabled={voiceBusy} onClick={onVoiceToggle}>
              {voice.running ? "■ Stop voice" : "🎙 Start voice"}
            </button>
            {voice.running && (
              <span className="voice-live">
                <span className={"bars " + voice.state}><i /><i /><i /><i /></span>
                {STATE_TEXT[voice.state] || voice.state}
              </span>
            )}
            <span style={{ flex: 1 }} />
            <button className="btn" disabled={voice.running || waiting} onClick={chat.reset}>↺ New conversation</button>
          </div>
        </div>
      </div>
      {showDetails && <TurnDetails debug={debug} />}
    </div>
  );
}
