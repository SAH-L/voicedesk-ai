import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { usePolling } from "./hooks.js";

// All chat state lives here (in App), so it survives switching tabs.
export function useChat({ voice, notify }) {
  const [sessionId, setSessionId] = useState(null);
  const [archive, setArchive] = useState([]);   // earlier calls shown above a divider
  const [current, setCurrent] = useState([]);   // messages of the current session
  const [ended, setEnded] = useState(false);
  const [waiting, setWaiting] = useState(false);
  const [selected, setSelected] = useState(null);
  const sessionRef = useRef(null);
  sessionRef.current = sessionId;

  const messages = [...archive, ...current];

  const begin = useCallback((sid, greeting) => {
    setSessionId(sid);
    setArchive([]);
    setCurrent(greeting ? [{ role: "agent", text: greeting }] : []);
    setEnded(false);
    setSelected(null);
  }, []);

  // Fresh conversation (also used on first load and after a profile switch).
  const reset = useCallback(async () => {
    try {
      const r = await api.chatReset();
      begin(r.session_id, r.greeting);
    } catch (e) {
      notify(e.message, "error");
    }
  }, [begin, notify]);

  const adopt = useCallback((r) => begin(r.session_id, r.greeting), [begin]);

  const send = useCallback(async (text) => {
    setCurrent((m) => [...m, { role: "user", text }]);
    setWaiting(true);
    try {
      const r = await api.chat(text);
      setCurrent((m) => [...m, { role: "agent", text: r.reply, filler: r.filler, debug: r.debug }]);
      setSelected(null);
      if (r.end_conversation) setEnded(true);
    } catch (e) {
      notify(e.message, "error");
    } finally {
      setWaiting(false);
    }
  }, [notify]);

  // While voice runs, follow its session and show messages as they are saved.
  useEffect(() => {
    if (voice.running && voice.session_id && voice.session_id !== sessionRef.current) {
      setArchive((a) => (sessionRef.current ? [...a, ...current, { role: "divider", text: "New conversation" }] : a));
      setCurrent([]);
      setEnded(false);
      setSessionId(voice.session_id);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [voice.running, voice.session_id]);

  usePolling(async () => {
    if (!voice.running || !voice.session_id || voice.session_id !== sessionRef.current) return;
    const rows = await api.messages(voice.session_id);
    setCurrent(rows.map((m) => ({ role: m.role, text: m.text, debug: m.debug, voice: m.role === "user" })));
  }, 1000, [voice.running, voice.session_id]);

  return { sessionId, messages, ended, waiting, selected, setSelected, send, reset, adopt };
}
