# AltBrain v2: stages and choices

How to read this: each stage says what was built, what was chosen over what, and the number behind it. "Not measured yet" means exactly that.

**Review order:** start with `tests/test_review.py` (one test per bug found in review), then `evals/retrieval.py`, `altbrain/chunking.py`, `altbrain/bm25.py`, `altbrain/index.py`, `altbrain/agent.py`, `altbrain/tools.py`, `altbrain/tracing.py`, then `pka_core.py`, `query_router.py` and `main.py`. All paths are under `backend/`. About 1100 lines in `altbrain/`.

```
/ask       question -> search your uploads -> gpt-4o streams an answer (traced)
/diagnose  alert -> agent loop -> [query_logs, search_docs] -> checked diagnosis
MCP        Claude / Cursor / Copilot -> the same three tools
search     dense (Chroma) + BM25 -> RRF -> optional cross-encoder -> top 5
```

## Results so far

50 answerable questions over 184 Microsoft Fabric docs. Metric: is the section holding the answer in the top 5?

| Setup | recall@5 | 95% CI | recall@1 |
|---|---|---|---|
| v1: fixed 1500-char chunks, dense | 0.76 | 0.64 to 0.88 | 0.54 |
| sections, dense | 0.74 | 0.62 to 0.86 | 0.48 |
| **sections, BM25** | **0.88** | 0.78 to 0.96 | 0.60 |
| sections, hybrid | 0.80 | 0.68 to 0.90 | 0.52 |

- **These use the offline LSA embedder, not OpenAI.** LSA is weak, so it drags dense and hybrid down. Do not quote them as the product's numbers.
- BM25 beats hybrid here. That can flip with real embeddings, or not. Your first task is to find out (last section).
- The intervals overlap. With 50 questions, one question is 2 points, so small gaps mean nothing.
- Section chunks alone did not help dense search. The gain came from BM25.
- Search with the first error line finds an accepted doc in the top 5 for 11 of 11 in-scope incidents (8 of 11 at rank 1 with hybrid, 11 of 11 with BM25). That is the no-LLM baseline the agent has to improve on by naming the cause.

- Hybrid was 0.82 before the chunker fixes below. One question slipped from rank 5 to 6. That is noise, so the CI baseline was reset to 0.80 and not tuned back up.

**Not measured yet:** OpenAI embeddings, the reranker, answer quality, agent pass rate, real cost per run. They need your API key or a model download. `python -m evals.run_all` measures all of it.

## Stage 1: evals first

| Choice | Instead of | Why |
|---|---|---|
| Fabric docs + synthetic logs | Your notes, or work data | Public, checkable, close to your on-call work. Nothing from Microsoft internal systems |
| Label = a sentence from the doc | Label = chunk id | Chunk ids change with every chunker. Sentences let v1 and v2 share one test |
| Several accepted answers per question | One | Queue expiry is stated in two docs. The first version marked correct results wrong: fixing it moved BM25 by 2 questions, v1 and hybrid by 3 each |
| 4 question types: exact, symptom, fact, howto | One average | Shows where a change helps. BM25 scores 1.00 on exact error codes |
| 8 questions the docs cannot answer | Only answerable ones | `evals/answers.py` checks that `/ask` refuses them and cites the right section on the other 50 |
| recall@5 as the main metric | An LLM judge | Free, repeatable, runs in CI |

**Weakness to admit:** the questions were written by an AI with the docs open, so wording may be easier than real alerts. Add 10 to 15 of your own.

## Stage 2: retrieval

| Choice | Instead of | Why |
|---|---|---|
| Split on headings, keep code and tables whole | Fixed windows | An error code stays with its fix. Oversized tables repeat their header |
| Prefix each chunk with title > heading | Raw text | "What to do" means nothing without knowing which error |
| Own BM25, 56 lines | `rank-bm25` | The tokenizer matters most: `Spark_System_ABFS_OperationFailed` is indexed whole and in parts |
| RRF, k = 60 | Weighted score sum | Cosine and BM25 scores have different scales. RRF only uses ranks |
| Reranker optional, off by default | Always on | Adds PyTorch and latency. Turn it on only if the eval says so |
| Keep Chroma, rebuild BM25 in memory | A second search service | One source of truth. Fine for thousands of chunks, wrong for millions |

**v1 bugs fixed on the way**
1. Every search that found something crashed (`self.RELEVANCE_THRESHOLD` did not exist).
2. Uploads vanished on restart: Chroma was running in memory only.
3. Deleting a file in one collection removed its record from all of them.
4. Uploading a file twice stored it twice.
5. Rate limits returned a server error instead of 429.
6. One streaming answer blocked every other request.

## Stage 3: agent and MCP

| Choice | Instead of | Why |
|---|---|---|
| Plain loop, 166 lines | LangGraph | One agent, three tools, no branches. You can explain every line |
| Finish through a `submit_diagnosis` tool | Parse free text | Typed fields the code can check |
| Code rejects ids no tool returned | Ask the model nicely | A prompt is a request. This is a check |
| Every citation carries a word-for-word quote, checked against the section | Id only | An id proves the section was seen. The quote proves the sentence exists |
| 8 steps, last one forces an answer | Open-ended | Bounded cost and time |
| Every failure becomes "needs a human" | Best guess | A wrong confident diagnosis is worse than a handover |
| Read-only tools | Restart or fix actions | Nothing the agent does can make an incident worse |
| One tool definition for agent and MCP | Two copies | They cannot drift apart |

The 12 incidents include one with no answer in the docs (right result: hand over) and one with a log line that tries to give the agent orders. A checked quote proves the sentence is real, not that the conclusion follows from it. That still needs the incident eval or a person.

## Stage 4: production

| Choice | Instead of | Why |
|---|---|---|
| JSON-lines traces + small CLI | Langfuse | No account needed. Langfuse is the next step if you want a UI |
| Unknown model price shows "unknown" | Zero | A silent zero makes cost numbers lie |
| CI uses the offline embedder | OpenAI in CI | No key, no cost, same result each time. It catches regressions, not final quality |
| Gate fails below 0.78 | Fail on any drop | Allows one question of movement |
| One shared `APP_TOKEN` | User accounts | One user. Fails closed: with no token set, only the same machine can call the API |
| Uploads deleted from disk after indexing | Keep originals | Deleting a document now really removes it |

## Known gaps

- The Docker image has not been built. The network here blocked Docker Hub.
- `gpt-4o` prices in `tracing.py` are from memory. Check them.
- Scanned PDFs are refused with a clear message. There is no OCR.
- One token for everyone who has it, no per-user data. Fine for you, wrong for a shared product.
- Behind a proxy such as Railway, rate limits count all visitors as one.
- One server process only, because the BM25 cache is in memory.
- LSA cannot embed uploads one by one, so the app itself needs `openai` or `local`.

## Second review: 18 bugs found in v2 itself

Tests are in `tests/test_review.py` (12 is in `tests/test_api.py`). They were written first and failed before the fix, except 7, which never showed up in a test run and was fixed from reading the code, and 12, tested after the fix.

**Lost data**
1. If embedding failed during a re-upload, the old version was already deleted. Now it embeds first.
2. A note starting with `---` lost everything up to the next `---`.
3. Sections called "Next steps" or "Related content" were dropped from your own notes. Now only from the bundled docs.
4. Notes written as headings only, or with several top-level headings, lost some of them.
5. A code block holding another code block was cut in the wrong place.

**Wrong or unsafe**

6. A docs index that crashed halfway stayed half-built for good. It now repairs itself, and picks up edited docs.
7. Search during an upload could read a half-updated index (the race).
8. `DELETE /collections/fabric-docs` would have broken the agent.
9. Uploaded files stayed on disk after you deleted them.
10. Changing the embedder was swallowed silently. It now stops at startup and says why.
11. Hindi and accented words were invisible to keyword search.
12. The Google Docs fetcher matched ids in any URL, and read a sign-in page as if it were the document.

**Confusing**

13. Unsupported, empty or damaged files gave a 500. Now 415 or 422 with a reason.
14. Short or odd collection names gave a 500. Now 400.
15. Files with `%` in the name could not be deleted.
16. The UI showed chunk counts as document counts.
17. A failure in the middle of an answer looked like a finished answer.
18. Newer reasoning models would have rejected our `temperature` setting.

The chunker was then fuzzed with 4,000 random documents: no word lost, no crash.

**Lesson worth telling in an interview:** the first round had 27 passing tests and a working demo, and still lost user data. The tests that found it asked "is every word still there?", not "does it run?".

## Do this next

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest -q                      # 63 tests
python -m evals.run_all --cheap          # gpt-4o-mini first, to check the setup
python -m evals.run_all                  # gpt-4o, writes evals/results/REPORT.md
```

1. `run_all` picks the best retrieval mode from the numbers. If it says `sparse`, set `RETRIEVAL_MODE=sparse` and write down why. That is a better interview story than "I used hybrid search".
2. It picks the mode and scores answers on the same questions, which flatters the result a little. Your own 10 to 15 questions fix that.
3. To try the reranker: `pip install -r requirements-rerank.txt`, then run it again.
4. Read every failed incident by hand before changing the prompt.

## Questions you should be able to answer

1. Why did better chunks not improve dense search, and why did BM25 win?
2. Why does RRF use ranks and not scores? What does it lose?
3. The agent quotes a real sentence but draws the wrong conclusion. Which check catches that? (Only the incident eval. What would you add?)
4. Why is a 0.80 to 0.88 difference not proof with 50 questions?
5. What breaks first at 1 million chunks?
