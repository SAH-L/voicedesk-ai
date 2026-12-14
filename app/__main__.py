"""Run the local API: venv/bin/python -m app"""

import threading

import uvicorn

from app.server import create_app
from config import cfg
from core.llm import LLM

cfg.setup_logging()


if __name__ == "__main__":
    threading.Thread(target=LLM().warm_up, name="llm-warmup", daemon=True).start()
    # 127.0.0.1 only — this server has no authentication.
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
