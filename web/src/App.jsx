import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { accentFor, usePolling } from "./hooks.js";
import { useChat } from "./useChat.js";
import Header from "./components/Header.jsx";
import Chat from "./components/Chat.jsx";
import Bookings from "./components/Bookings.jsx";
import History from "./components/History.jsx";
import Profiles from "./components/Profiles.jsx";
import Toasts from "./components/Toasts.jsx";

const TABS = [["chat", "Chat"], ["bookings", "Bookings"], ["history", "History"], ["profiles", "Profiles"]];

export default function App() {
  const [tab, setTabState] = useState(() => {
    const h = window.location.hash.slice(1);
    return TABS.some(([id]) => id === h) ? h : "chat";
  });
  const setTab = (id) => { window.location.hash = id; setTabState(id); };
  const [status, setStatus] = useState(null);
  const [voice, setVoice] = useState({ running: false, state: "idle", session_id: null });
  const [profiles, setProfiles] = useState([]);
  const [detail, setDetail] = useState(null);       // active profile's full JSON
  const [down, setDown] = useState(false);
  const [switching, setSwitching] = useState(false);
  const [voiceBusy, setVoiceBusy] = useState(false);
  const [toasts, setToasts] = useState([]);
  const initialised = useRef(false);

  const notify = useCallback((text, kind = "info") => {
    const id = Math.random();
    setToasts((t) => [...t, { id, text, kind }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 4500);
  }, []);

  const chat = useChat({ voice, notify });
  const onErr = useCallback(() => setDown(true), []);

  usePolling(async () => { setStatus(await api.status()); setDown(false); }, 2000, [], onErr);
  usePolling(async () => { setVoice(await api.voiceStatus()); }, 1000, [], onErr);
  const refreshProfiles = useCallback(async () => setProfiles(await api.profiles()), []);
  usePolling(refreshProfiles, 5000, [], onErr);

  const activeId = status?.profile;
  useEffect(() => {
    if (activeId) api.profile(activeId).then(setDetail).catch(() => {});
  }, [activeId, profiles]);

  // First load: follow a running voice call, otherwise start a fresh conversation.
  useEffect(() => {
    if (initialised.current || !status) return;
    initialised.current = true;
    if (voice.running) chat.adopt({ session_id: voice.session_id });
    else chat.reset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status]);

  const switchProfile = async (id) => {
    setSwitching(true);
    try {
      const r = await api.activate(id);
      chat.adopt(r);
      setStatus(await api.status());
      await refreshProfiles();
      setTab("chat");
    } catch (e) {
      notify(e.message, "error");
    } finally {
      setSwitching(false);
    }
  };

  const toggleVoice = async () => {
    setVoiceBusy(true);
    try {
      if (voice.running) {
        setVoice(await api.voiceStop());
      } else {
        const r = await api.voiceStart();
        chat.adopt({ session_id: r.session_id });
        setVoice(r);
      }
    } catch (e) {
      notify(e.message, "error");
    } finally {
      setVoiceBusy(false);
    }
  };

  // A saved profile that is active has already been re-activated by the server.
  const profileSaved = async (id) => {
    await refreshProfiles();
    if (id === activeId && !voice.running) chat.reset();
  };

  return (
    <div className="shell" style={{ gridTemplateRows: down ? "auto 64px 1fr" : "64px 1fr" }}>
      {down && <div className="banner">Server not reachable at 127.0.0.1:8000. Start it with: venv/bin/python -m app</div>}
      <Header status={status} voice={voice} profiles={profiles} onPick={switchProfile} />
      <div className="body">
        <nav className="sidebar">
          {TABS.map(([id, label]) => (
            <button key={id} className={"nav " + (tab === id ? "active" : "")} onClick={() => setTab(id)}>{label}</button>
          ))}
          <div style={{ flex: 1 }} />
          {detail && (
            <div className="caption" style={{ padding: "0 14px" }}>
              Talking to <b style={{ background: accentFor(detail.id), padding: "0 8px", borderRadius: 9999, color: "#000" }}>{detail.agent_name}</b>
            </div>
          )}
        </nav>
        <main className={"main " + (tab === "chat" ? "flush" : "")}>
          {tab === "chat" && <Chat chat={chat} voice={voice} onVoiceToggle={toggleVoice} voiceBusy={voiceBusy} />}
          {tab === "bookings" && <Bookings profileId={activeId} label={detail?.booking?.label} notify={notify} />}
          {tab === "history" && <History profileId={activeId} notify={notify} />}
          {tab === "profiles" && <Profiles activeId={activeId} onActivate={switchProfile} onSaved={profileSaved} notify={notify} />}
        </main>
      </div>
      {switching && <div className="overlay">Switching…</div>}
      <Toasts items={toasts} />
    </div>
  );
}
