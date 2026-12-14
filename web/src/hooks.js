import { useEffect, useRef } from "react";

// Run `fn` now and then every `ms`. Errors are passed to onError, never thrown.
export function usePolling(fn, ms, deps = [], onError) {
  const fnRef = useRef(fn);
  fnRef.current = fn;
  const errRef = useRef(onError);
  errRef.current = onError;
  useEffect(() => {
    let alive = true;
    const tick = async () => {
      try {
        await fnRef.current();
      } catch (e) {
        if (alive) errRef.current?.(e);
      }
    };
    tick();
    const id = setInterval(tick, ms);
    return () => {
      alive = false;
      clearInterval(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ms, ...deps]);
}

export const ACCENTS = { clinic: "#62aef0", hotel: "#ffb110", college: "#f64932" };
export const accentFor = (id) => ACCENTS[id] || "#f6d5b8";

export function fmtTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return d.toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

// Which brain a profile uses.
export const MODE_LABEL = { hybrid: "DeBERTa + Gemini", nlu: "DeBERTa", llm: "Gemini" };
