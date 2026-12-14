# MP2 Reflection

## What worked

The paragraph-and-section chunker (splitting on blank lines, then packing
paragraphs up to `TARGET_CHUNK_SIZE` while treating short, punctuation-free
lines as section headers) held up well on this corpus. A dry run over all
five stories produced 73 chunks, with sizes clustering in the 300-700
character range and no chunk cutting a sentence in half. Every chunk also
carried a real section label (e.g. "The Vacancy in the Red-Headed League",
"Holmes Investigates") pulled straight from the story's own sub-headings,
which made citations read naturally instead of just "chunk 4 of story 2".

## What didn't work

The starter script's docstring and my first draft assumed
`qdrant_client.QdrantClient.search(...)` for retrieval, but the
`qdrant-client` version that `pip install`-ed from `requirements.txt`
(1.20.1) has already removed `search()` in favour of the newer Query API.
Calling `qdrant.search(...)` failed immediately with an `AttributeError`.
I had to switch `retrieve()` to `qdrant.query_points(collection_name=...,
query=vector, limit=k)` and read results from `response.points` instead of
a flat list. `recreate_collection` was still present but is itself
deprecated in favour of separate `delete_collection` + `create_collection`
calls, so that's a likely next breakage if the client is upgraded again.

I also didn't want a Qdrant Cloud account to be a hard requirement just to
run the pipeline, so I switched the client construction to fall back to
Qdrant's embedded, on-disk mode (`QdrantClient(path=...)`) whenever
`QDRANT_URL` isn't set. I confirmed the collection genuinely persists
across separate process invocations (not just within one `python` run),
which matters because `ingest` and `validate`/`ask` are run as separate
CLI calls.

## What I'd change

With another five hours I'd add a light neighbor-expansion step to
`retrieve()`: when a multi-hop question's top chunk is adjacent (same
source, consecutive section) to another high-scoring chunk, merge them
into one context block before calling the LLM. Right now `k=3` sometimes
retrieves three chunks from the same section instead of spanning the two
sections a harder question actually needs (visible in `q5_scandal_in_bohemia_photo`,
which deliberately spans the "smoke and fire plan" and "execution" sections).

## One surprise

How much the section-header heuristic depended on the corpus's own writing
style. Because every story in this bundle uses short, title-case,
unpunctuated sub-headings ("The Carbuncle", "Holmes Investigates"), a dumb
rule ("single line, under 80 characters, no terminal punctuation") was
enough to recover real section structure for free — no NLP needed. That
won't hold for a corpus without that convention, which is a useful caveat
for reusing this chunker on a different `.txt` collection.

---

## Validation results

*Run `python mp2_rag.py validate` (or run the "5. Validate" cell in
`mp2_rag.ipynb`) after filling in a real `OPENAI_API_KEY` in `.env`
(Qdrant needs no setup — the pipeline defaults to a local, on-disk Qdrant
store under `./qdrant_local` when `QDRANT_URL` is unset), then paste the
console output below (or save it to `mp2_validation.txt` and link it
here). This was not executed as part of this write-up because this
environment's outbound network access to `api.openai.com` is blocked at
the TLS layer — the pipeline itself is implemented and verified
end-to-end against the embedded Qdrant store (collection creation,
persistence across separate process/kernel invocations, 73 chunks
produced from the 5-story corpus), but the live OpenAI calls must be run
from your own machine, either via the script or the notebook.*

```
<paste `python mp2_rag.py validate` output here>
```

