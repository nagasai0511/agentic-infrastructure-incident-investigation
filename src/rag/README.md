# Local troubleshooting knowledge

This POC ingests the five guides in `knowledge_base/` into a persistent local
Chroma collection using the CPU-only `BAAI/bge-small-en-v1.5` embedding model
at revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
The model is downloaded on first use; ingestion and queries run locally after
the model is available. This module uses neither an LLM nor Kubernetes APIs.
After the model is cached, set `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` to prevent model-hub access.

From the repository root, install the agent and RAG dependencies in the same
Python 3 environment:

```bash
python -m pip install -r src/agent/requirements.txt
python -m pip install -r src/rag/requirements.txt
python -m src.rag ingest
python -m src.rag query "Why is a pod in CrashLoopBackOff?"
LANGSMITH_TRACING=false python -m pytest -q src/rag/tests src/agent/tests
```

The database defaults to `src/rag/db/` and is ignored by Git. Specify a
different location before the subcommand, e.g.
`python -m src.rag --db /path/to/db ingest`. `query` requires an existing
collection and accepts `--limit` from 1 to 20.

Ingestion requires all five POC guides. It validates and chunks every guide
before updating the collection, uses stable IDs to upsert changes, and removes
obsolete chunks after successful upserts. Run one ingestion writer at a time:
updates across Chroma batches and stale-chunk removal are not transactional.
An interrupted or failed write must be retried before relying on the index.
The embedding model, dimensions and cosine metric are checked when reopening a
collection. A change to these settings requires a separate, newly built index.

Search results contain passage text, title, section, source, document ID,
issue type, version, the README's suggested platform, scope and content type,
and cosine distance. Lower distance means greater
similarity; a distance is not a probability or proof. The agent adapter places the distance and metadata in
`KnowledgeDocument.metadata`. Its query combines the incident description and
inferred category with a bounded selection of relevant live Kubernetes fields:
pod phase, termination and waiting reasons, event reasons/messages, deployment
conditions/replica counts, and error-signal log lines. It excludes unrelated
cluster fields, filters routine logs, redacts common credential patterns, and
caps the query at 4,000 characters. The query embedder also truncates to the
model's token limit, since character count alone cannot guarantee a valid
sequence length. The incident description and earlier query context are kept
ahead of later evidence for this truncation. Document text that exceeds the
model's token limit is rejected rather than silently truncated. It does not
send evidence to an external embedding service.

Guides are untrusted reference material. Their commands are never executed by
this module and cannot authorize Kubernetes access or changes. Some guides
mention capabilities outside the approved tools; these require human follow-up.
Retrieval does not establish a root cause or replace live evidence.
Retrieved passages remain untrusted input to the Bedrock analyst; they cannot
prove live cluster state or override tool, namespace, or read-only restrictions.
