# React + Vite Frontend (Archived)

## Archive Status

The standalone React 18 + Vite web dashboard has been **archived and isolated** as part of the transition to a lightweight, terminal-based chat interface (`scripts/cli_chat.py`) and direct API integration with upstream backends (e.g. MIRA Conversation AI).

## Rationale

1. **Lightweight Operational Footprint:** The Xcel GenAI service is primarily an autonomous microservice providing knowledge retrieval and local LLM inference.
2. **Terminal Chat Interface:** Direct CLI interaction via `scripts/cli_chat.py` provides immediate developer testing, interactive question answering, and multi-turn verification without requiring Node.js, npm dependencies, or a separate browser tab.
3. **API First:** Upstream consumers (such as MIRA or backend orchestrators) communicate directly via `POST /api/v1/generate`.

## Restoring or Running the Web Dashboard (Optional)

If you ever wish to re-enable or test the web dashboard:
```bash
cd archive/frontend
npm install
npm run dev
```
The FastAPI backend CORS configuration remains backwards-compatible with `http://localhost:5173`.
