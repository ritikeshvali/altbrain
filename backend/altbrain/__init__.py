"""AltBrain v2: retrieval, on-call agent, MCP server and tracing."""
import os
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
# Everything written at runtime goes here. Point it at a mounted volume when deployed.
DATA_DIR = Path(os.getenv("DATA_DIR", BACKEND))
