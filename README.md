# AltBrain

Search your own documents, and diagnose data-platform alerts with cited sources.

- **Ask:** upload PDF, DOCX, TXT or MD files and get streamed answers with citations.
- **Diagnose:** paste an alert. An agent reads the logs, searches the Microsoft Fabric docs and returns a cause, the fix steps and its sources, or says it needs a human.
- **MCP:** use the same tools from Claude, Cursor or Copilot.

The logs are synthetic. Design choices, eval results and known gaps are in [DECISIONS.md](DECISIONS.md).

## Run it

```bash
cd backend
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # add OPENAI_API_KEY
python main.py                                        # http://localhost:8000

cd ../frontend && npm install && npm start            # http://localhost:3000
```

The first diagnosis indexes the docs (about 1,900 sections), so it is slower than the rest.

## Test and evaluate

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest -q
python -m evals.retrieval --embedder lsa --gate       # offline, what CI runs
python -m evals.run_all                               # real models, writes evals/results/REPORT.md
python -m altbrain.tracing                            # steps, time, tokens and cost per run
```

## MCP

```json
{"mcpServers": {"altbrain": {
  "command": "/path/to/backend/venv/bin/python",
  "args": ["-m", "altbrain.mcp_server"],
  "env": {"PYTHONPATH": "/path/to/backend"}}}}
```

## Deploy

`backend/Dockerfile` runs the API. Mount a volume at `/data` and set `OPENAI_API_KEY`, `APP_TOKEN` and `FRONTEND_URL`. The web page asks for the token once. Without `APP_TOKEN`, the API refuses every remote call.

The bundled docs are © Microsoft, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See `backend/data/README.md`.
