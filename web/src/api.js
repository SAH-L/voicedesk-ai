// Thin fetch wrapper. Every failure becomes an ApiError with a readable message.
export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function req(method, path, body) {
  let res;
  try {
    res = await fetch("/api" + path, {
      method,
      headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiError("Server not reachable at 127.0.0.1:8000", 0);
  }
  let data = null;
  try {
    data = await res.json();
  } catch {
    /* empty body */
  }
  if (!res.ok) throw new ApiError(data?.error || `Request failed (${res.status})`, res.status);
  return data;
}

const q = (params) => {
  const s = new URLSearchParams(Object.entries(params).filter(([, v]) => v)).toString();
  return s ? "?" + s : "";
};

export const api = {
  status: () => req("GET", "/status"),
  profiles: () => req("GET", "/profiles"),
  profile: (id) => req("GET", `/profiles/${id}`),
  saveProfile: (id, data) => req("PUT", `/profiles/${id}`, data),
  activate: (id) => req("POST", `/profiles/${id}/activate`),
  chat: (text) => req("POST", "/chat", { text }),
  chatReset: () => req("POST", "/chat/reset"),
  voiceStart: () => req("POST", "/voice/start"),
  voiceStop: () => req("POST", "/voice/stop"),
  voiceStatus: () => req("GET", "/voice/status"),
  bookings: (status) => req("GET", "/bookings" + q({ status })),
  cancelBooking: (ref) => req("POST", `/bookings/${ref}/cancel`),
  sessions: (profile) => req("GET", "/sessions" + q({ profile })),
  messages: (id) => req("GET", `/sessions/${id}/messages`),
};
