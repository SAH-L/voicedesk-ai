# Demo script — Thu 17 Dec 2026 (about 7 minutes)

Use a **headset** (the speaker otherwise feeds back into the mic).

## Before you start (2 minutes, every time)

```bash
venv/bin/python main.py --reset-demo     # clears old bookings + history, adds fictional ones
HF_HUB_OFFLINE=1 venv/bin/python -m app  # leave running; open http://127.0.0.1:8000
```

- Header should show **Apex Medical Clinic**, `LLM ok` (green) and `Voice idle`.
- Chat tab open, Bookings tab in a second window if you have one.
- Wi-Fi on. Gemini is needed for: clinic FAQ answers, hotel, college.

## The run

| # | Time | You do / say | Expect | Point out |
|---|---|---|---|---|
| 1 | 0:30 | **Intro** (no demo) | | "Runs on this laptop. One agent, many businesses. Only the LLM is online." |
| 2 | 2:00 | Click **Start voice**. Say: *"What are your opening hours?"* | Agent answers 8 AM to 6 PM, Mon–Fri | Works even offline (answered from the profile FAQ) |
| | | *"I'd like to book a checkup."* | Asks for the date | |
| | | *"Tomorrow."* → *"3 PM."* → *"Priya Sharma."* | Reads the booking back, asks to confirm | **Nothing is saved yet** |
| | | *"Yes."* | "Done… Your reference is R …" | Open **Bookings**: the new row is there |
| 3 | 1:00 | Stop voice. Chat tab → click the agent's last message | Turn details: intent, slots, route, booking ref, timings | "Look inside the brain" |
| 4 | 1:30 | Header → **Seaview Residency**. Type: *"Is breakfast included?"* | Yes, 7 to 10:30 AM | Same app, different business. Bookings tab: clinic bookings are gone |
| | | *"I'd like to book a deluxe room for 2 nights from Monday for 2 guests, my name is Rohan Mehta."* | Reads it back (Deluxe, date, 2 nights, 2 guests), asks to confirm | LLM only *proposes* |
| | | *"Yes."* | "Done. Your reference is R …" | Row appears in Bookings |
| 5 | 1:00 | **Profiles** → Seaview → Edit → fact "Late checkout until 2 PM costs 1,000 rupees." → change to **1,500** → Save | Toast "Saved. New conversations use it." | |
| | | Chat → type: *"How much is late checkout?"* | "1,500 rupees" | Change took effect without retraining |
| 6 | 0:30 | Header → **Greenfield Institute**. Type: *"What are the B.Tech fees?"* | 1,50,000 rupees per year | |
| 7 | 0:30 | Header → **Apex Medical Clinic**. Start voice, say: *"I have chest pain."* | Emergency reply: dial 112 (108 ambulance) | Handled without the LLM |

Spare line if there is time: *"Cancel my appointment, Priya Sharma."* → *"Yes."* → row turns cancelled.

## If something goes wrong

| Problem | Do this |
|---|---|
| Mic or voice fails | Same script by text in the Chat screen |
| No internet / Gemini down | Clinic booking and FAQs still work (local NLU). Hotel and college answer FAQs from their profile; bookings there need Gemini, so skip steps 4–5 booking |
| Speech is slow (more than ~2 s before it speaks) | Set `TTS_ENGINE=say` in `.env`, restart the server |
| Web UI fails | `venv/bin/python main.py --text --profile hotel` in the terminal |
| Agent does something odd | Click **New conversation**; say "sorry, let me start again" |
| Everything fails | Play the backup recording |

## Mac setup checklist (do by Mon 14 Dec)

- [ ] Python 3.11, `python3.11 -m venv venv && venv/bin/pip install -r requirements.txt`
- [ ] Copy `.env` by hand (never through git): `GEMINI_API_KEY`, `DEVICE=auto`
- [ ] Run `venv/bin/python main.py --check` once **with** internet (downloads models)
- [ ] Run it again with `HF_HUB_OFFLINE=1`: nothing may download
- [ ] `npm --prefix web install && npm --prefix web run build`
- [ ] Try one voice turn. If speech starts later than ~2 s, use `TTS_ENGINE=say`
- [ ] Hotel booking with the real Gemini key works (never tested without a key)
- [ ] Mic permission granted to the terminal (System Settings → Privacy → Microphone)

## Rehearsals

- [ ] Tue 15 Dec: full run on Linux, record the backup video, feature freeze
- [ ] Wed 16 Dec: two timed runs on the Mac; fix only real bugs
- [ ] Thu 17 Dec: `--reset-demo`, one quick run, present

## Report and viva notes

- **Architecture:** `docs/voice_brain_architecture.excalidraw`.
- **Two modes:** trained NLU (fast, offline, clinic only) versus Gemini with tools (flexible, new businesses with no training). Profiles are JSON files.
- **Safety:** confirmation before any booking is saved; "booked" is only said after the database write succeeded; answers are grounded in the profile's facts; emergencies go to 112/108 without the LLM; logs are PII-redacted and user text is DEBUG-only.
- **Numbers to quote:** NLU accuracy from the training run (take it from your training logs); per-turn timings (NLU / LLM / total) from the Turn details panel.
- **Limits to admit:** the NLU model only knows clinic intents; one caller at a time; local only, no telephony.
- **Future work:** `docs/GENERIC_VOICE_AGENT_ARCHITECTURE.md` (telephony, Hindi, local LLM, retrieval over documents, caller memory).
