import hmac
import logging
import os
import re
import tempfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()   # before the altbrain imports, which read DATA_DIR

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from altbrain import DATA_DIR
from altbrain.extract import Unreadable, Unsupported
from altbrain.oncall import OnCall
from gdoc_fetcher import GoogleDocFetcher
from pka_core import MultiCollectionPKA, UnknownCollection
from query_router import QueryRouter

log = logging.getLogger("altbrain")
MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_GDOCS = 3

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not set in .env")

DATA_DIR.mkdir(parents=True, exist_ok=True)
pka = MultiCollectionPKA(api_key, db_path=str(DATA_DIR / "pka.db"))
router = QueryRouter(api_key)
gdoc_fetcher = GoogleDocFetcher()
oncall = OnCall(pka.chroma_client, pka.embedder, pka.reranker, api_key)


def require_token(request: Request) -> None:
    """Every data route needs APP_TOKEN. Without one set, only this machine may call the API,
    so a forgotten setting fails closed instead of exposing the documents."""
    token = os.getenv("APP_TOKEN", "")
    if not token:
        if request.client and request.client.host in {"127.0.0.1", "::1"}:
            return
        raise HTTPException(status_code=503, detail="APP_TOKEN is not set on the server")
    sent = request.headers.get("authorization", "").removeprefix("Bearer ")
    if not hmac.compare_digest(sent.encode(), token.encode()):
        raise HTTPException(status_code=401, detail="Wrong or missing access token")


app = FastAPI(title="AltBrain - Your Second Mind")
data = Depends(require_token)

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", os.getenv("FRONTEND_URL", "http://localhost:3000")],
    allow_methods=["GET", "POST", "DELETE"],
    allow_credentials=False,
    allow_headers=["Authorization", "Content-Type"],
)


@app.exception_handler(UnknownCollection)
async def unknown_collection(_: Request, exc: UnknownCollection):
    return JSONResponse(status_code=404, content={"detail": f"No collection named {exc}"})


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    collections: list[str]
    gdoc_links: list[str] = Field(default=[], max_length=MAX_GDOCS)


class DiagnoseRequest(BaseModel):
    alert: str = Field(min_length=3, max_length=4000)


class CreateCollectionRequest(BaseModel):
    # Chroma's own rule: 3 or more characters, starting and ending with a letter or digit.
    name: str
    description: str = Field(default="", max_length=500)


@app.get("/")
async def root():
    return {"status": "ok"}


@app.get("/collections", dependencies=[data])
def list_collections():
    return {"collections": pka.list_collections()}


@app.post("/collections", dependencies=[data])
def create_collection(req: CreateCollectionRequest):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{1,48}[a-zA-Z0-9]", req.name):
        raise HTTPException(status_code=400, detail="Use 3 to 50 letters, digits, - or _, starting and ending with a letter or digit")
    try:
        pka.create_collection(req.name, req.description)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "created", "name": req.name}


@app.delete("/collections/{name}", dependencies=[data])
def delete_collection(name: str):
    pka.delete_collection(name)
    return {"status": "deleted"}


@app.post("/ingest", dependencies=[data])
@limiter.limit("20/minute")
async def ingest_file(request: Request, file: UploadFile = File(...), collection: str = Form(...)):
    name = Path((file.filename or "").replace("\\", "/")).name
    body = await file.read(MAX_FILE_SIZE + 1)
    if len(body) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB)")
    # The parsers want a path. The copy is gone as soon as the text is indexed.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{Path(name).suffix.lower()}"
        path.write_bytes(body)
        try:
            result = await run_in_threadpool(pka.ingest_document, str(path), collection, name)
        except Unsupported as e:
            raise HTTPException(status_code=415, detail=str(e))
        except Unreadable as e:
            raise HTTPException(status_code=422, detail=str(e))
    return {"status": "success", "filename": name, "collection": collection, "chunks": result["chunks"]}


@app.post("/ask", dependencies=[data])
@limiter.limit("10/minute")
async def ask_question(request: Request, req: AskRequest):
    context = await run_in_threadpool(pka.search_multi_collection, req.query, req.collections, 5)
    try:
        docs = [await gdoc_fetcher.fetch_content(link) for link in req.gdoc_links]
    except Exception as e:
        log.warning("google doc fetch failed: %s", e)
        raise HTTPException(status_code=400, detail="Could not read a Google Doc. Check that the link is right and "
                                                    "sharing is set to anyone with the link.")
    extra = {"content": "\n\n".join(docs)} if docs else None

    async def generate():
        try:
            async for piece in router.synthesize_answer(req.query, context, extra):
                yield piece
        except Exception:   # the 200 is already sent, so the reader has to be told in the text
            log.exception("answer failed")
            yield "\n\n[The answer stopped because of a server error. Try again.]"
    return StreamingResponse(generate(), media_type="text/plain")


@app.post("/diagnose", dependencies=[data])
@limiter.limit("5/minute")
def diagnose_alert(request: Request, req: DiagnoseRequest):
    """Run the on-call agent. A plain def, so FastAPI runs it in a worker thread."""
    return oncall.diagnose(req.alert).to_dict()


@app.get("/documents/{collection}", dependencies=[data])
def list_documents(collection: str):
    return {"collection": collection, "documents": pka.list_documents(collection)}


@app.delete("/documents/{collection}", dependencies=[data])
def delete_document(collection: str, filename: str = Query(...)):
    if not pka.delete_document(collection, filename):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "deleted", "filename": filename}


if __name__ == "__main__":
    import uvicorn
    # Local runs stay on this machine unless a token is set.
    uvicorn.run(app, host="0.0.0.0" if os.getenv("APP_TOKEN") else "127.0.0.1", port=int(os.getenv("PORT", "8000")))
