CLAUDE.md — MedLens AI Backend

Project memory for Claude Code. Read this file fully before every task. It defines what we are building, the stack, the architecture rules and the definition of done. If a request conflicts with this file, stop and ask.

1. What we are building

MedLens is the backend service for a counterfeit-medicine verification product in Nigeria.

A buyer holding a drug pack has no fast, reliable way to tell whether it is genuine before using it. Fake drugs cause treatment failure, drug resistance, deaths and financial loss. NAFDAC scratch codes do not cover every product and can be copied.

The service takes a photo of a drug pack and answers one question:

"Is this pack likely genuine, suspicious or unregistered, and how confident are we?"

As a side effect, it records where suspicious scans happen so regulators (NAFDAC and state regulators) can see hotspots.

Core capabilities
Extract: read NAFDAC number, product name, batch number and expiry from a photo (barcode/DataMatrix first, then OCR, then a vision LLM for hard cases).
Verify: look the extracted details up in a registered-products database that stands in for the NAFDAC Greenbook (exact match first, then fuzzy match to absorb OCR errors).
Score: combine signals (record found or not, expired, batch seen in too many places, visual mismatch with genuine reference packs, image quality) into a risk level with a confidence value.
Report: log every scan with a privacy-safe location and expose hotspot endpoints that cluster suspicious scans by place and time.
Assist (AI layer for professional users only): regulators, pharmacists and manufacturers get an evidence-grounded assistant and investigation agents. It answers from a knowledge base of regulatory documents (NAFDAC public alerts, recall notices, Greenbook exports, product leaflets, SOPs) with citations, drafts case summaries and hotspot briefings, and is exposed through API endpoints and a Model Context Protocol server. Every consequential action goes through human approval.
Why RAG and document ingestion are in scope

The verdict on a pack is not produced by RAG or an agent; it comes from the deterministic pipeline and the RiskScorer. RAG exists because regulators and pharmacists need answers grounded in documents that change weekly and are mostly PDFs and web notices ("Has NAFDAC issued an alert for this brand?", "What does the recall notice for batch X say?"). Ingested alerts also feed a scan signal: a match against a published counterfeit alert raises risk.

Out of scope (do NOT build)
Any frontend, mobile app, web UI or admin dashboard.
WhatsApp, USSD, SMS conversations, voice, push notifications or any other user channel.
Multi-language user-facing text (store reason codes; translation is a client concern).
Chat UIs. The assistant exists only as API endpoints (with streaming) and an MCP server.
Any AI feature for anonymous consumers beyond the scan verdict. Consumers never talk to an LLM directly.

The only outbound SMS allowed is the OTP for login, behind a provider interface, with a console provider in development.

The API (OpenAPI docs at /docs) and the test suite are the product surface for now.

2. Tech stack (Python only)

Use these tools. Do not add a dependency outside this list without asking first and explaining why.

Layer	Tool	Notes
Runtime / packaging	Python 3.12+, uv	uv for venv, lockfile (uv.lock) and scripts
Web framework	FastAPI + Uvicorn, one Uvicorn process per container (no Gunicorn)	Async everywhere on the request path; scale by adding containers
Validation	Pydantic v2	Request/response schemas, JSON Schema for LLM structured output
Config	pydantic-settings	Missing or invalid env var must fail startup
Database	PostgreSQL 17 + pgvector + PostGIS + pg_trgm	Vectors for pack embeddings, PostGIS for hotspots, trigram for fuzzy names
ORM / migrations	SQLAlchemy 2.0 (async) + asyncpg + Alembic + GeoAlchemy2 + pgvector-python	Real Vector and Geography column types
Worker DB driver	psycopg 3 (sync engine)	Celery tasks use a sync session, not asyncpg
Pooling	PgBouncer (transaction mode)	asyncpg must disable prepared statement caches (see §7)
Cache / counters	Redis via redis.asyncio	Cache, rate limits, batch-velocity counters, token revocation
Jobs	Celery + Redis broker + Celery Beat + Flower	Retries, routing, priorities, schedules
Object storage	S3 / Cloudflare R2, MinIO locally, via aioboto3 (API) and boto3 (workers)	Lifecycle rules for retention
Barcodes / DataMatrix	zxing-cpp (fallback pyzbar)	Deterministic and cheap: always try before OCR
Image quality	OpenCV (Laplacian variance blur, brightness), Pillow	Quality gate runs in the Celery worker, never in the API; bad photos get a retake reason
OCR	Tesseract via pytesseract (primary) behind the OcrEngine interface	PaddleOCR is a blocked candidate, decided in the OCR phase by a benchmark on 100+ real labelled photos against a vision-LLM fallback
Vision LLM	anthropic Python SDK behind our own LLMGateway; LiteLLM optional adapter	Structured JSON output validated by Pydantic
Image embeddings	DINOv2-small (384-d) or OpenCLIP ViT-B/32 (512-d) on ONNX Runtime	Dimension is config, not hard-coded
Duplicate detection	SHA-256 in the API (exact duplicates); imagehash perceptual hash in the worker	Same photo resubmitted, replay attempts
Text embeddings	multilingual-e5-small (384-d) via sentence-transformers, exported to ONNX Runtime for serving	Local, free, CPU-friendly; model name and dimension in the model registry
Reranking	ms-marco-MiniLM-L-6-v2 cross-encoder on ONNX Runtime (bge-reranker-base as the comparison baseline; decision log "Reranker")	Re-orders top-k retrieval results; its score is the assistant's evidence bar
Model runtime	onnxruntime + tokenizers (ml group, worker image)	No torch at run time
Model export	onnx + torch (CPU) + sentence-transformers (ml-export group: the image's export stage and development, never the runtime image)	Exports checked against the originals: cosine > 0.99
Vector store	pgvector in the same Postgres (HNSW, halfvec for large tables) + Postgres full-text (tsvector) for hybrid search	One database to secure, back up and scope by tenant; Qdrant only if pgvector stops scaling
Document ingestion	pypdf + pdfplumber (tables), PaddleOCR for scanned PDFs, trafilatura (HTML notices), python-docx, openpyxl	Custom structure-aware chunker
PII detection	presidio-analyzer + presidio-anonymizer	Scrub PII before embedding, logging or sending to an LLM
LLM providers	anthropic SDK (primary) behind LLMGateway; LiteLLM adapter optional	Model IDs live only in the model registry/config, never in code
Agents	Own agent loop on the Anthropic tool-use API with Pydantic tool schemas (optional: Pydantic AI)	Small, auditable, easy to pause for human approval
Model Context Protocol	mcp Python SDK (FastMCP), streamable HTTP transport, mounted on its own ASGI app	Read-heavy tools for regulators, OAuth/JWT-protected
Evaluation	pytest golden sets + custom metrics; ragas optional for RAG metrics	Runs in CI and nightly
Token counting	Anthropic count_tokens API, tiktoken only as a rough local estimate	Budget checks before calls
Risk scoring	Weighted rules first, then scikit-learn / LightGBM with calibration	Behind a RiskScorer interface; version every model
Hotspots	PostGIS ST_ClusterDBSCAN (primary), scikit-learn HDBSCAN (offline analysis)	
Auth	PyJWT (EdDSA/Ed25519 via cryptography), pwdlib[argon2], pyotp (TOTP MFA)	Phone OTP for consumers via Termii / Africa's Talking provider interface
Rate limiting	fastapi-limiter or a custom Redis sliding-window (Lua)	Distributed limits
Sanitising	nh3	Strip HTML from any free-text field
Upload safety	FastAPI UploadFile + python-multipart (>= 0.0.18) + python-magic + Pillow re-encode	Check real type by content, reject polyglots, re-encode, strip EXIF; only re-encoded bytes are stored
Resilience	purgatory (async circuit breaker) + tenacity (retries)	Around LLM, OCR service, S3, SMS
Logging	structlog (JSON)	request_id, trace_id, user_id, org_id on every line
Metrics	prometheus-fastapi-instrumentator + prometheus_client	Custom business metrics
Tracing	OpenTelemetry (FastAPI, SQLAlchemy, Redis, Celery, httpx instrumentations)	OTLP export
Errors	Sentry SDK	FastAPI + Celery integrations
Request context	contextvars	No globals for per-request state
Quality	Ruff (lint + format), mypy (strict), pytest, pytest-asyncio, pytest-cov, httpx, testcontainers, pre-commit, pip-audit, bandit	Branch coverage, fail_under = 85
Packaging	Docker (multi-stage, non-root), docker compose	
3. Architecture

Modular monolith with one codebase and two process types: the API (FastAPI) and workers (Celery). Modules are organised by domain, and each module is layered.

Router (HTTP only) → Service (business logic, transactions) → Repository (SQL only) → Models
                         ↘ Ports (interfaces) → Adapters (OCR, LLM, S3, SMS, embeddings)

Rules:

Routers parse input, call one service method, return a schema. No SQL, no business rules.
Services own business logic and transaction boundaries. They depend on repositories and ports (Protocols), never on concrete adapters.
Repositories are the only place that writes SQL. Every query that touches tenant data takes a TenantContext and filters by it.
Adapters implement ports and are swapped through dependency injection. Every adapter has a fake for tests.
Schemas (Pydantic) and models (SQLAlchemy) are separate. Never return an ORM object from a route.
Modules talk to each other through service interfaces or domain events, never by importing another module's repository.
Side effects that must survive a crash (enqueue job, emit event) go through the transactional outbox.
All LLM calls go through LLMGateway (the model control plane). No module imports the anthropic SDK directly. The gateway handles model routing, budgets, caching, retries, circuit breaking, guardrails, logging and cost metering.
Naming: "MCP" is ambiguous here. The Model Control Plane lives in modules/control_plane/; the Model Context Protocol server lives in mcp_server/. Never call either just "mcp" in code.
AI layer
Client / MCP host
   → API or MCP server (auth, RBAC, rate limit)
      → Agent runtime (plan → tool calls → guardrails → HITL approvals)
         → Tools (typed service calls, scoped by TenantContext)
         → RAG (hybrid retrieve → rerank → grounded generate → cite)
         → Memory (session, case, user/org long-term)
      → LLMGateway / Model Control Plane (registry, router, budget, cache, breaker, logging)
         → Providers (Anthropic, local ONNX models)
Folder structure
medlens/
├── pyproject.toml
├── uv.lock
├── alembic.ini
├── Dockerfile
├── docker-compose.yml
├── docker/
│   ├── postgres/Dockerfile          # postgres:17 + postgis + pgvector
│   ├── pgbouncer/
│   └── observability/               # otel-collector, prometheus, grafana, jaeger configs
├── migrations/                      # Alembic
├── seed/                            # products.csv, reference images, fake test cases
├── src/medlens/
│   ├── main.py                      # app factory create_app()
│   ├── core/
│   │   ├── config.py                # pydantic-settings
│   │   ├── logging.py               # structlog setup
│   │   ├── context.py               # contextvars: request_id, user, tenant
│   │   ├── errors.py                # domain exceptions + RFC 9457 handlers
│   │   ├── security.py              # hashing, JWT, key rotation
│   │   ├── middleware.py            # request id, security headers, body limit, timing
│   │   ├── telemetry.py             # OTel + Sentry + Prometheus
│   │   └── pagination.py            # cursor pagination
│   ├── db/
│   │   ├── base.py                  # DeclarativeBase, naming conventions, mixins
│   │   ├── session.py               # async engine/session (API), sync engine (workers)
│   │   └── types.py                 # custom column types
│   ├── cache/                       # redis client, cache-aside helpers, locks
│   ├── ratelimit/
│   ├── queue/
│   │   ├── celery_app.py
│   │   ├── outbox.py
│   │   └── beat_schedule.py
│   ├── ports/                       # Protocols: OcrEngine, LLMPort, EmbeddingPort, StoragePort, SMSPort, BarcodePort
│   ├── adapters/                    # real + fake implementations of each port
│   ├── ai/
│   │   ├── gateway/                 # LLMGateway: routing, budgets, cache, breaker, logging
│   │   ├── guardrails/              # input/output/tool guards, injection & PII filters
│   │   ├── prompts/                 # versioned prompt templates (files) + registry loader
│   │   └── evals/                   # golden sets, metrics, eval runner
│   ├── mcp_server/                  # Model Context Protocol server (FastMCP)
│   ├── modules/
│   │   ├── control_plane/           # model registry, routes, flags, budgets, kill switches
│   │   ├── embeddings/              # embedding models, versions, re-embedding jobs
│   │   ├── knowledge/               # sources, documents, ingestion pipeline, chunks
│   │   ├── rag/                     # retrieval, rerank, grounded answers, citations
│   │   ├── agents/                  # agent definitions, runtime, tools, runs, steps
│   │   ├── hitl/                    # approval requests, review tasks, feedback, labels
│   │   ├── memory/                  # conversations, case memory, long-term memories
│   │   ├── auth/                    # router, service, schemas, repository, models
│   │   ├── users/
│   │   ├── organizations/           # orgs, memberships, branches
│   │   ├── rbac/                    # roles, permissions, policies
│   │   ├── products/                # registered products, batches, reference images
│   │   ├── scans/                   # upload, status, results
│   │   ├── verification/            # pipeline stages + risk scoring
│   │   ├── cases/                   # human review queue for high-risk scans
│   │   ├── hotspots/
│   │   └── audit/
│   └── workers/                     # Celery task modules
└── tests/
    ├── unit/
    ├── integration/                 # testcontainers Postgres + Redis
    ├── e2e/
    └── fixtures/                    # sample pack images (genuine, fake, blurry)
4. Domain model (summary)

Entities

User: consumer, health worker, org staff, regulator, platform admin. Phone is the consumer identity; email+password for staff.
Organization with a type: pharmacy, ppmv (patent medicine vendor), clinic, manufacturer, distributor, regulator. Regulators have a jurisdiction (national or a list of states).
Membership: user ↔ organization with a role. A user can belong to several organizations.
Branch / Location: physical premises of an org (PostGIS point).
Product: registered product (NAFDAC number unique, brand name, generic name, strength, dosage form, pack size, manufacturer org, registration status, expiry of registration).
Batch: manufacturer-declared batch (batch number, manufacture date, expiry date, quantity, distribution states).
ReferenceImage: verified genuine pack image of a product (S3 key, embedding vector, perceptual hash, side: front/back/blister).
Scan: one verification request (image key, phash, quality metrics, extracted fields, matched product/batch, signals, risk level, risk score, confidence, scorer version, privacy-safe location, status).
Case: review item opened for high-risk scans, assigned to a regulator or pharmacist reviewer, with lab-result outcome (feeds future model training labels).
HotspotSnapshot: periodic cluster result (centroid, radius, scan count, products involved, time window, severity).
AuditLog: append-only record of security-relevant actions.
OutboxEvent, IdempotencyKey, RefreshToken, ApiKey.

AI entities

EmbeddingModel: registered embedding model (name, modality image/text, dimension, version, status active/shadow/retired).
KnowledgeSource (e.g. NAFDAC alerts page, Greenbook export, manufacturer leaflets, internal SOPs) with visibility (public, org, regulator-only) and trust level.
Document (source, title, uri, content hash, published_at, version, status) and Chunk (text, section path, page, token count, embedding, tsvector, metadata such as NAFDAC numbers, batch numbers and brands mentioned).
ModelRoute / PromptTemplate / FeatureFlag / Budget: control-plane configuration.
LLMCall: one metered call (route, model, prompt version, tokens in/out, cache hits, cost, latency, outcome, guardrail results).
AgentRun / AgentStep: an agent execution and each tool call or model turn in it.
ApprovalRequest: an agent or system action waiting for a human decision.
Feedback / Label: human judgements on answers, verdicts and cases (training and eval data).
Conversation / Message / Memory: short-term and long-term memory records.

Verdicts (never say "safe" or "100% genuine"):

LIKELY_GENUINE
SUSPICIOUS
UNREGISTERED
INCONCLUSIVE (unreadable or poor-quality photo; tell the client to retake)
5. AI system principles (non-negotiable)
The verdict on a pack is deterministic and explainable. LLMs may extract fields from a hard image (validated by schema) but never decide the verdict. Agents and RAG never change a scan's verdict; only a human case review can.
Grounded or silent. RAG answers cite chunk ids; if retrieval is weak, the answer is "I don't have enough evidence", not a guess.
Least privilege for agents. Tools are typed service calls scoped by the caller's TenantContext and permissions. Agents cannot do anything the human using them cannot do.
Humans approve consequential actions: publishing an alert, notifying a manufacturer, closing a case, changing a verdict, approving reference images, adding knowledge from an untrusted source.
Untrusted text is data, not instructions. Pack text, OCR output, documents, web pages and memories are wrapped and labelled as untrusted in prompts and never allowed to change tools, roles or policy.
Every AI output is traceable: model, model version, prompt version, retrieved chunk ids, tools called, cost and the human who approved it.
Budgets are enforced before the call, not discovered on the invoice.
Every AI feature has a fallback and a kill switch and degrades to a safe, non-AI behaviour.
No PII in prompts, embeddings or memories unless the feature requires it and the data is minimised first.
6. Coding conventions
Type hints everywhere; mypy --strict passes.
Ruff for lint and format; no unused imports, no bare except.
async def on the request path; never call blocking I/O or CPU-heavy work inside the event loop. OCR, ONNX inference, the OpenCV quality gate and perceptual hashing run in Celery workers; the ml dependency group is installed only in the worker image. The API's only image work is Pillow validation and re-encoding plus a SHA-256 hash, inside run_in_threadpool.
Client guidance (not built here): the mobile app should run an on-device blur check before uploading to save a round trip. The worker's quality gate stays authoritative.
Uploads: only the Pillow re-encoded JPEG from validate_image_upload (core/uploads.py) is ever stored or passed on, never the original upload. JPEGs may carry trailing data (phones append depth maps and motion-photo video); the polyglot checks stay as extra defence. The request body limit (BodySizeLimitMiddleware) runs before multipart parsing. python-multipart must stay >= 0.0.18.
Domain errors are exceptions in core/errors.py mapped to RFC 9457 application/problem+json responses. Never leak stack traces, SQL or internal IDs of other tenants.
Problem types are urn:medlens:problem:<slug>. The prefix exists only as PROBLEM_TYPE_PREFIX in core/errors.py.
Deployment: one Uvicorn process per container, no Gunicorn: uvicorn medlens.main:create_app --factory --host 0.0.0.0 --port 8000 --proxy-headers. Scale by running more containers; set FORWARDED_ALLOW_IPS to the load balancer's address.
Testing: pytest-cov in the dev group, branch coverage, fail_under = 85 (pyproject.toml). CI runs pytest --cov.
IDs are UUIDv7 (time-ordered). Timestamps are timestamptz in UTC.
All list endpoints use cursor pagination.
All public routes live under /api/v1.
No secrets in code, tests or logs. Use SecretStr in settings.
Every external call (LLM, SMS, S3, OCR service) has a timeout, retry policy and circuit breaker.
Log events, not prose: log.info("scan.scored", scan_id=..., verdict=..., score=...).
Phone numbers are normalised to E.164 (+234...).
7. Known gotchas (follow these)
PgBouncer transaction mode + asyncpg: set statement_cache_size=0 in connect_args and prepared_statement_cache_size=0 in the SQLAlchemy URL/engine options, or queries will fail randomly under load.
Celery is not async: workers use the sync SQLAlchemy engine (psycopg 3). Do not call asyncio.run per task.
Load ONNX / OCR models once per worker process (worker_process_init signal), never per task.
pgvector: use an HNSW index with vector_cosine_ops; set hnsw.ef_search per query when needed.
PostGIS clustering: transform points to a metric CRS (EPSG:32632, UTM 32N covers most of Nigeria) before ST_ClusterDBSCAN so eps is in metres.
Partitioned scans table: the primary key must include the partition key (id, created_at).
Embedding dimensions differ per model. Store each embedding model's vectors in a table (or column) for that model version; never mix vectors from two models in one index. Re-embedding is a background migration, not an in-place update.
Anthropic prompt caching only pays off when the stable prefix (system prompt, tool definitions, static context) comes first and is byte-identical across calls. Put variable content last.
Model IDs change. Keep them in the model registry with aliases (fast, balanced, deep); check docs.claude.com for current IDs.
MCP streamable HTTP needs its own ASGI mount and lifespan; share auth with the API, not sessions.
Alembic autogenerate does not understand extensions, partitions, HNSW indexes or trigram indexes well: write those parts by hand with op.execute.
8. Definition of done (every task)
Code follows the architecture rules above.
uv run ruff check . && uv run ruff format --check . passes.
uv run mypy src passes.
uv run pytest --cov passes, with new tests for new behaviour (unit + integration where DB/Redis is involved). Coverage of changed code is 85% or higher.
AI features have an eval set, a fallback, a kill switch, cost metering and guardrail tests (prompt injection at minimum).
New endpoints have summaries, descriptions, examples and documented error responses in OpenAPI.
Migrations upgrade and downgrade cleanly.
You finish with a short summary: what changed, how to run it, what is left, and any decision I need to make.

Work one phase at a time. Do not start the next phase until I say so.

MVP scope (M0-M6, 2026-11-03)

The MVP is built on this codebase, not as a separate project: everything above still applies, and where the MVP prompts (MVP_PROMPTS.md, CLAUDE_MVP.md) differ from the existing design, the existing design stays and the difference is logged below. The MVP adds:
M3: the LLMGateway (control plane: tiers, versioned prompt files, budgets, kill switch, metering in llm_calls, circuit breaker, structured output with one repair turn), real readers in the worker (OpenCV quality gate, zxing-cpp GS1 DataMatrix, Tesseract when installed), vision-LLM extraction of missing fields, CLIP image embeddings, a fixed disclaimer on scan results, synthetic test packs (tests/fixtures/packs, seed/test_packs).
M4: verdict overrides through case lab results (audited), the case evidence photo, hotspots (PostGIS DBSCAN, cached), the stats summary, the manufacturer report.
M5: the knowledge base (document upload, worker ingestion, chunks with vectors and full-text search, published alerts as a scan signal), hybrid search with Reciprocal Rank Fusion, the grounded assistant.
M6: distributed rate limits, security headers, HTTP and scan metrics (API and workers), the AI usage report, scripts/eval.py, scripts/demo.sh, README.md.
Out of scope for the MVP, as in §1: agents, the MCP server, memory, any UI or messaging channel.

9. Decision log

Newest last. Each entry overrides the phase prompts and anything above that it contradicts. Every hard-to-reverse choice gets an entry with: date and title, Decision, Why, Alternatives rejected, Revisit when, Decided by ("owner", or "agent-proposed, owner-approved"; anything still awaiting review says so).

2026-11-02 Tesseract-first OCR
  Decision: Tesseract (pytesseract) is the primary OCR engine behind the OcrEngine port. PaddleOCR is a blocked candidate: it needs the paddlepaddle runtime, which is not installed.
  Why: avoid committing to a heavy runtime before measuring accuracy on real Nigerian packs.
  Alternatives rejected: PaddleOCR now (heavy runtime, unmeasured gain); a vision LLM as the primary reader (cost and latency on every scan; LLMs are for hard cases only).
  Revisit when: the OCR phase benchmark on 100+ real labelled pack photos (Tesseract vs PaddleOCR vs the vision-LLM fallback) is in.
  Decided by: owner.

2026-11-02 One OpenCV build
  Decision: only opencv-python-headless (<5) is installed; opencv-contrib-python, pulled in by paddleocr/paddlex, is blocked with a uv override in pyproject.toml.
  Why: both builds ship the same cv2 module and whichever installs last silently wins; paddlex is tested against OpenCV 4.
  Alternatives rejected: the contrib build everywhere (larger, unneeded modules); letting both install (non-deterministic).
  Revisit when: a contrib-only module is needed, or PaddleOCR is adopted and requires contrib.
  Decided by: agent-proposed, owner-approved.

2026-11-02 Worker-side quality gate
  Decision: the API does Pillow validation and re-encoding plus SHA-256 only. The quality gate (blur, brightness, size) and the perceptual hash run in the worker; the ml group stays worker-only. Supersedes Phase 5 steps 2-3, which put them in the API.
  Why: keeps the API image slim and its event loop free of CPU-heavy work.
  Alternatives rejected: the gate in the API via run_in_threadpool (OpenCV in the API image, CPU contention with requests); client-side checks only (not authoritative).
  Revisit when: retake feedback through the asynchronous path proves too slow for users.
  Decided by: owner.

2026-11-02 URN problem types
  Decision: RFC 9457 problem types are urn:medlens:problem:<slug>; the prefix exists only as PROBLEM_TYPE_PREFIX in core/errors.py.
  Why: stable identifiers clients can branch on, without depending on a documentation domain.
  Alternatives rejected: https URLs on a docs domain (needs a permanent domain and hosted pages; breaks if either changes); about:blank with a custom code field (no machine-readable type).
  Revisit when: public developer docs get a permanent domain (problem pages can be linked from the docs; the URNs stay).
  Decided by: agent-proposed, owner-approved.

2026-11-02 Coverage tooling
  Decision: pytest-cov in the dev group; branch coverage; fail_under = 85; CI runs pytest --cov.
  Why: the Definition of Done requires measured coverage.
  Alternatives rejected: line coverage only (misses untested branches); no threshold.
  Revisit when: the suite is split across CI jobs (coverage must then be combined).
  Decided by: agent-proposed, owner-approved.

2026-11-03 No Gunicorn
  Decision: one Uvicorn process per container: uvicorn medlens.main:create_app --factory --host 0.0.0.0 --port 8000 --proxy-headers; uvicorn-worker removed; FORWARDED_ALLOW_IPS is the load balancer's address.
  Why: Uvicorn's Gunicorn worker is deprecated, and the orchestrator already restarts and scales containers, so a process manager inside adds nothing.
  Alternatives rejected: Gunicorn with uvicorn-worker (deprecated); uvicorn --workers (a second process manager; per-process metrics need multiprocess mode).
  Revisit when: deploying somewhere without an orchestrator, where one host must run several processes.
  Decided by: owner.

2026-11-03 Trailing JPEG data and upload policy
  Decision: JPEG trailing data is allowed; the polyglot checks stay as extra defence; only the Pillow re-encoded bytes are ever stored or passed on; the body-size limit runs before multipart parsing; python-multipart >= 0.0.18.
  Why: Android phones append depth maps and motion-photo video after the JPEG end marker; re-encoding discards everything that is not pixels; 0.0.18 fixes CVE-2024-53981 (multipart DoS).
  Alternatives rejected: rejecting trailing data (fails many genuine phone photos); storing originals (keeps attacker-controlled bytes and EXIF location).
  Revisit when: a decoder vulnerability shows re-encoding does not neutralise a payload, or investigations need original files (that would need a separate quarantined store).
  Decided by: agent-proposed, owner-approved.

2026-11-03 Phase 0-1 defaults
  Decision: health probes live at /health/* outside /api/v1. Module routers are built with core.routing.api_v1_router() and carry their full path. Local MinIO is Chainguard's image pinned by digest. Nigerian states are ISO 3166-2:NG codes (NG-LA); names are accepted on input.
  Why: probes must not change with the API version; FastAPI no longer flattens included routers, so a prefix added at include time is missing from route templates in logs and metrics; upstream MinIO stopped publishing images in October 2025; ISO codes are unambiguous.
  Alternatives rejected: probes under /api/v1; prefixes at include time; unpinned or unmaintained MinIO images; free-text state names.
  Revisit when: FastAPI flattens routers again, or Chainguard's free MinIO image goes away.
  Decided by: agent-proposed, owner-approved.

2026-11-03 Environment files (amended by "Secrets have no defaults" below)
  Decision: .env.example documents every variable (application and docker compose) with its default and Required. and Secret. markers, and holds no real values. Local values live only in the gitignored .env, created or updated by `make dev-secrets` (scripts/sync_env.py; `make env` is an alias): it keeps existing values, adds new variables, generates random local secrets, backs up the old file, writes mode 600, and refuses a .env for staging or production. docker compose takes credentials only from .env. Tests fail if the template drifts from the code or compose.
  Why: no secrets or environment-specific values in the repository, and one documented contract for every environment.
  Alternatives rejected: a committed .env with local values; compose fallback credentials.
  Revisit when: deployments move to a secret manager that should also feed local development.
  Decided by: owner (request), agent-proposed design, owner-approved.

2026-11-03 Secrets have no defaults
  Decision: every secret is a required setting with no default in code: database password, S3 secret key, JWT signing keys, field-encryption keys, HMAC pepper. .env.example shows the placeholder CHANGE_ME for them, which every environment rejects. Staging and production also reject well-known values, and secrets we choose ourselves shorter than 32 characters (provider-issued API keys and DSNs are exempt from the length rule). Tests generate random secrets per run. Non-secret settings keep their defaults.
  Why: a default secret in code is a secret in Git, and a deployment that forgets one should fail at startup, not run on a known key.
  Alternatives rejected: development defaults rejected only in staging and production (the previous approach: secrets still in code, local and test running on public keys); an empty template (no hint of the expected shape).
  Revisit when: a secret manager integration replaces environment variables.
  Decided by: owner.

2026-11-03 Token revocation while Redis is down (amended 2026-12-07 by "API metrics on their own port; route authentication checked")
  Decision: session revocation lives in Redis. If Redis cannot answer, consumer actions fail open (a revoked consumer token works until it expires, at most 15 minutes). Sessions holding any permission beyond scan:create, scan:read_own and product:read, and routes that change credentials or mint tokens (password change, account deletion, MFA enrolment, switch organization), fall back to Postgres: access tokens issued before users.tokens_valid_after are rejected. That timestamp is stamped whenever all of a user's sessions end (log out everywhere, password change, erasure). Every skipped check increments medlens_auth_revocation_checks_skipped_total; fallbacks are counted by result; alerts MedLensRedisDown (critical) and MedLensRevocationChecksSkipped (warning) are in docker/observability/alerts.yml.
  Why: a Redis outage must not take scanning down; the consumer exposure is bounded by the token lifetime, while privileged actions are where a revoked token does damage.
  Alternatives rejected: fail closed (a Redis outage becomes an API outage); fail open for everyone (revoked staff tokens keep privileged access); always check Postgres (database load on the hottest path).
  Consequences, agent-proposed and awaiting owner review: readiness reports a Redis outage as "degraded" (HTTP 200) so instances stay in the load balancer; the API probes its dependencies every 15 s for the medlens_dependency_up gauge; /metrics is served on the API port and must not be routed publicly; switch-organization always requires a live session in Postgres; single-session logouts are visible in Redis only.
  Revisit when: the access-token lifetime grows past 15 minutes; Redis becomes highly available enough to fail closed; or revocations published during an outage need replaying (Phase 6 outbox).
  Decided by: owner (the policy, metric and alert); consequences as noted.

2026-11-03 Manufacturers cannot see raw scans
  Decision: manufacturer roles hold no scan:read_org, scan:read_all or scan:read_signals, not even for their own products. Roadmap: reports:read_own, an aggregated per-product report of flagged-scan counts by state and ISO week, with cells under 5 suppressed.
  Why: raw scans carry locations and reveal who checks which medicines; manufacturers need trends, not individual scans; signals would also teach counterfeiters what the checks look for.
  Alternatives rejected: raw scans of own products (re-identification risk); no manufacturer insight at all (they are key partners in recalls).
  Revisit when: the reports endpoint is built, or a manufacturer needs scan-level evidence (that goes through a regulator's case).
  Decided by: owner.

2026-11-03 Audit log access and immutability
  Decision: reading the audit log (audit:read) is platform-admin only for the MVP. audit_logs is append-only: a trigger blocks UPDATE, DELETE and TRUNCATE for every role (migration 0005), and the application role has none of those privileges (0006). Roadmap: audit:read_regulatory for regulators, limited to recall, approval and product-status entries in their jurisdiction.
  Why: audit entries hold security events of every tenant; immutability must not depend on application code.
  Alternatives rejected: regulators reading the whole log (other tenants' security events); append-only enforced in application code only (bypassable).
  Revisit when: regulators need recall and approval trails (ship audit:read_regulatory), or a retention law requires purging (needs a separate maintenance role, never the application role).
  Decided by: owner.

2026-11-03 No distributor role
  Decision: distributors use the pharmacy roles (pharmacy_staff and pharmacy_admin may be held in distributor organizations).
  Why: until bulk stock verification exists their needs match a pharmacy's; a separate role would duplicate the matrix.
  Alternatives rejected: a distributor role now (no distinct permissions yet); no access for distributors.
  Revisit when: bulk stock verification is built.
  Decided by: owner.

2026-11-03 Greenbook data handling (amended 2026-11-13 by "Register sources and command names")
  Decision: Git holds only a 50-product sample (seed/products.csv) and its provenance (seed/PROVENANCE.md: source, date, terms). Full snapshots live outside Git; seed/greenbook-snapshot.json names the current one with its SHA-256 and row count, and `make greenbook-import-snapshot` (python -m medlens.seed.greenbook import) refuses any file that does not match. The import upserts product facts only: it never creates organizations or removes a manufacturer link, and it never overwrites or removes hand-typed rows.
  Why: the register publishes no terms ("(c) NAFDAC, all rights reserved"); the checksum makes every import reproducible and tamper-evident; the repository stays small.
  Alternatives rejected: the full snapshot in Git or Git LFS (redistribution, repository bloat); fetching the live site during imports (not reproducible, depends on a third-party site's uptime).
  Revisit when: NAFDAC publishes terms or an API, or a data-sharing agreement is signed.
  Decided by: owner. Storage location agent-proposed, awaiting owner choice: private object storage rather than a public release file, until the terms allow redistribution.

2026-11-03 Scan submission contract (Phase 5)
  Decision: POST /api/v1/scans answers 202 with a status URL; the verdict comes from the worker and clients poll. Guests must send X-Device-Id (an app-generated id, stored only as a keyed hash): it lets them read their own scans and scopes duplicates and idempotency keys. Idempotency-Key replays for 24 hours; the same key with a different request is a 409 (urn:medlens:problem:idempotency-key-reused). The same photo (SHA-256) from the same person or device within 24 hours returns the earlier scan with 200; a near-identical photo (perceptual hash within 6 bits, checked in the worker) gets the earlier answer. Coordinates are snapped to a 0.01-degree cell plus geohash-6 before storage. The state comes from the client form field; coordinates are not mapped to a state until boundary data is loaded.
  Why: no consumer talks to an LLM or waits on OCR in the request path; guests need a stable handle without accounts; probing with edited photos must teach nothing.
  Alternatives rejected: synchronous verification in the request (ties API latency to OCR; the Phase 6 fast path covers short queues); guest result tokens per scan (a device id also serves dedupe and idempotency); nearest-state-capital lookup (wrong near borders, and wrong data is worse than none).
  Revisit when: state boundary data is loaded (derive the state from coordinates), or clients cannot send a device id.
  Decided by: agent-proposed, awaiting owner review.

2026-11-03 Manufacturer submissions need human review (Phase 5)
  Decision: a manufacturer is linked to a product only through a product claim approved by a person holding product:review (regulator_admin, platform_admin); reference images are used for visual matching only after the same approval. product:review cannot be delegated to API keys. Batch numbers are not public: only the product's manufacturer, regulators and platform admins see them. Batch CSV imports are all or nothing with a per-row report. Regulator organizations are created by platform admins only; other organizations start pending_verification and grant nothing until a platform admin verifies them.
  Why: claims and reference images change what the verdict trusts (CLAUDE.md §5: humans approve consequential actions); batch numbers would help counterfeiters label fakes.
  Alternatives rejected: self-service product links; partial CSV imports (a half-applied file is hard to reason about and to retry).
  Revisit when: manufacturers onboard at volume and review becomes the bottleneck (consider evidence-based auto-approval with sampling).
  Decided by: agent-proposed, awaiting owner review.

2026-11-03 Invitations without messaging (Phase 5)
  Decision: invitations go to a phone number or e-mail address, return their token once to the inviter, and are accepted by a signed-in account with that phone or e-mail. MedLens sends nothing (CLAUDE.md §1 allows only the login OTP). Tokens expire after 7 days; a new invitation replaces an open one for the same person.
  Alternatives rejected: sending invitation SMS or e-mail (out of scope); accepting by token alone (a leaked token would let anyone join).
  Revisit when: an e-mail channel is approved.
  Decided by: agent-proposed, awaiting owner review.

2026-11-03 Scoring v1 and case routing (Phase 5)
  Decision: WeightedRuleScorer v1 (verification/scoring.py). Hard rules: no registered record with a clearly read number is UNREGISTERED; registration revoked and a NAFDAC number belonging to another product are SUSPICIOUS with high priority; an expired pack is SUSPICIOUS. A lapsed registration is a weighted signal, not a hard rule. Thresholds 0.3 and 0.6 are settings. SUSPICIOUS high-priority and UNREGISTERED scans open one case, routed to the most local active regulator covering the scan's state (national for none). Regulators see cases in their jurisdiction plus those routed to them. Lab results become labels and never change the stored verdict.
  Why: about a third of Greenbook registrations are past their expiry date while products stay on sale during renewal, so a hard rule would flag a third of the market; local agencies act faster.
  Alternatives rejected: expired registration as a hard rule (see Why); cases visible to the assigned regulator only (state agencies could not see cases routed nationally).
  Revisit when: enough lab-confirmed labels exist to fit and calibrate a model scorer.
  Decided by: agent-proposed, awaiting owner review.

2026-11-03 Queue architecture (Phase 6)
  Decision: six queues (scans.pipeline, ml.ocr, ml.embed, llm, events, maintenance) on Redis with JSON messages, late acknowledgement, re-delivery when a worker dies, prefetch 1, soft and hard time limits, a visibility timeout longer than the longest task, and ignored results (business results live in Postgres). The whole verification pipeline runs in one scans.pipeline task on ML-capable workers; ml.ocr and ml.embed take standalone heavy jobs (reference-image embeddings, benchmarks, re-embedding). Side effects go through the transactional outbox; Beat runs the relay every second (SELECT ... FOR UPDATE SKIP LOCKED, exponential backoff, dead-lettering after 10 attempts). Each outbox event stores the request context, so tasks log under the original request id. Tasks retry only transient errors (storage, database, Redis, timeouts) with exponential backoff and jitter; final failures land in failed_tasks, listed and requeued by platform admins. Backpressure: above 200 queued scans the estimated wait grows, above 2000 POST /scans answers 503 with Retry-After. The sync fast path (wait for the verdict on Redis pub/sub) exists but is off by default (MEDLENS_QUEUE__SYNC_WAIT_SECONDS=0). Revocations are also written to the outbox, so revocations made while Redis is down reach it later.
  Why: one task per scan fetches the photo once and avoids hand-offs between queues, at the cost of scaling OCR and orchestration together; queue separation keeps a backlog of one kind of work from starving the others.
  Alternatives rejected: a chain of tasks per pipeline stage on the ml queues (image shuttling and latency for little gain at MVP volume); storing results in the Celery backend (two sources of truth); enabling the fast path by default (ties API workers to the queue; measure first).
  Revisit when: OCR dominates worker CPU and needs its own scaling (split the OCR stage onto ml.ocr), or measured p50 scan latency makes the fast path worth enabling.
  Decided by: agent-proposed (the phase asked for this trade-off), awaiting owner review.

2026-11-03 MVP on the current codebase
  Decision: implement MVP phases M3-M6 on the existing modules; keep the existing design where the MVP prompts differ (logged in the entries below); add an MVP scope section to this file.
  Why: M0-M2 and most of M3-M4 already existed in a stricter form; a rewrite would lose tested security work.
  Alternatives rejected: a separate MVP codebase; replacing CLAUDE.md with CLAUDE_MVP.md.
  Revisit when: never for the MVP; later phases follow the main plan.
  Decided by: owner.

2026-11-03 MVP model and reader stack (amended by "Models on ONNX Runtime" below)
  Decision: image embeddings are clip-ViT-B-32 (512-d) and text embeddings multilingual-e5-small (384-d), both through sentence-transformers on CPU torch (pytorch-cpu index) in the worker-only ml group; OCR is Tesseract (pytesseract, apt tesseract-ocr in the worker image) and is optional at run time; paddleocr moved to its own ocr-benchmark group, out of every image. Dimensions are settings read by migrations; migration 0012 resizes reference_images.embedding to the configured dimension and clears old vectors.
  Why: sentence-transformers loads both models with one dependency and no export step; the CPU wheel keeps the worker image far smaller than CUDA torch.
  Alternatives rejected: ONNX Runtime exports now (an export and parity check per model before any measurement); DINOv2 (no text tower if CLIP text search is wanted later); PaddleOCR in the worker (blocked by the OCR decision above).
  Revisit when: worker CPU or image size matters (export both models to ONNX Runtime), or the OCR benchmark is in.
  Decided by: agent-proposed, awaiting owner review.

2026-11-03 LLM gateway behaviour
  Decision: the Anthropic SDK's own retries (MEDLENS_LLM__MAX_RETRIES, transient errors only, honouring Retry-After) inside a request timeout, plus a purgatory circuit breaker, instead of tenacity; structured output through output_config.format with the Pydantic model's JSON schema and one repair turn; tiers fast (claude-haiku-5-5) and balanced (claude-sonnet-5-5) in settings with per-model prices; the system prompt is the cached prefix and untrusted content is wrapped in <untrusted_*> tags after it; server-side refusal fallbacks are enabled on the balanced tier (MEDLENS_LLM__REFUSAL_FALLBACK). AI is off by default (MEDLENS_LLM__ENABLED=false).
  Why: SDK retries already classify retryable errors correctly, and stacking tenacity on them multiplies attempts; schema-constrained output removes most repair turns.
  Alternatives rejected: tenacity around the SDK (double retries); prefilled JSON (not supported with structured output); LiteLLM (one provider today).
  Revisit when: a second provider is added (LiteLLM adapter), or refusal fallbacks change cost or behaviour noticeably.
  Decided by: agent-proposed, awaiting owner review.

2026-11-03 Sync fast path on (supersedes part of "Queue architecture")
  Decision: MEDLENS_QUEUE__SYNC_WAIT_SECONDS defaults to 8: POST /scans waits up to 8 s for the worker's result when the queue is short, then falls back to 202 and polling.
  Why: most scans finish in seconds; one round trip is a better client experience.
  Alternatives rejected: polling only (the previous default).
  Revisit when: API containers spend too long waiting under load (lower it or turn it off).
  Decided by: owner.

2026-11-03 Cases open through the outbox
  Decision: high-risk scans open their case in a follow-up task triggered by the scan.completed outbox event (same commit as the verdict), not in the scan's own transaction as M4 asks.
  Why: the event is committed with the verdict, so the case cannot be lost; opening it separately keeps routing and its failures out of the scoring transaction.
  Alternatives rejected: case creation in the scoring transaction (a routing error would roll back the verdict).
  Revisit when: regulators need the case visible at the same instant as the verdict.
  Decided by: agent-proposed, awaiting owner review.

2026-11-03 Verdict overrides (amends "Scoring v1 and case routing"; accepted with amendments 2026-11-04)
  Decision: scans keep pipeline_verdict (the scorer's, immutable once set: a database trigger rejects changes) and final_verdict (what clients see). A case decision may set final_verdict once the case has a lab result: counterfeit allows SUSPICIOUS or UNREGISTERED, genuine allows LIKELY_GENUINE, inconclusive nothing. Every override records overridden_by, overridden_at, override_case_id, override_lab_result and a required override_note (a check constraint enforces it), is audited (scan.verdict_overridden) and is reversible with a note (POST /cases/{id}/override/revert, audited as scan.verdict_override_reverted). Only regulators who review cases and platform admins may override. API responses show final_verdict and reviewed; regulators also see the pipeline verdict and the override details. Hotspots, statistics and the manufacturer report use final_verdict; GET /stats/accuracy compares pipeline_verdict with lab labels per scorer version.
  Why: only a human decision backed by a lab result may change what clients see, and the scorer's own output must stay measurable against those results.
  Alternatives rejected: overwriting the scorer's verdict (no accuracy measurement); overrides without a lab result or a note (no evidence or reason); irreversible overrides.
  Revisit when: overrides need a second reviewer.
  Decided by: agent-proposed, owner-approved with amendments.

2026-11-03 Scorer v2: official alerts and recalls (accepted with amendments 2026-11-04)
  Decision: only documents of kind alert or recall that are official (a regulator vouches for the source) and active (not withdrawn) trigger these rules; both flags are set on upload or with PATCH /knowledge/documents/{id}, audited. An alert naming the product and the pack's batch is a hard rule: SUSPICIOUS, high priority, opens a case (PUBLISHED_ALERT). An alert naming the product only raises risk (signal product_alert, weight 0.35, reason ALERT_FOR_THIS_PRODUCT) and makes the pack high priority, opening a case, only together with another negative finding. A recall covering the batch (or every batch) makes a genuine pack SUSPICIOUS (RECALLED_BATCH) with advice DO_NOT_USE_RETURN and opens no case by itself. Notices are matched from labelled NAFDAC numbers and labelled batch numbers containing a digit in the same chunk. The scorer stays weighted-rules-v2 (amended before release).
  Why: a product-wide alert is weaker evidence than one naming the batch; a recall is a quality problem, not counterfeiting; unofficial or withdrawn notices must not flag packs.
  Alternatives rejected: every alert as a hard rule (product-wide alerts would flag every genuine pack of the brand); recalls as counterfeit cases.
  Revisit when: alerts produce false matches (then require a reviewer to confirm extracted alerts).
  Decided by: agent-proposed, owner-approved with amendments.

2026-11-03 Knowledge ingestion and search
  Decision: uploads are stored and ingested by a Celery task (outbox event knowledge.document_uploaded) on the ml.embed queue, not a FastAPI BackgroundTask; the API gets question embeddings from a worker (task medlens.knowledge.embed_query, result backend, 5 s timeout) and searches on keywords and NAFDAC numbers alone when that fails; chunks without vectors (no model, seeded documents) are embedded by an hourly backfill. Documents are professional or regulator-only. PDFs with scripts, attachments or forms are refused; scanned PDFs without a text layer fail as unreadable (no OCR for documents yet).
  Why: the embedding model is worker-only (CLAUDE.md §6), and a BackgroundTask dies with its API container.
  Alternatives rejected: embedding models in the API image; BackgroundTasks; failing searches when no worker answers.
  Revisit when: question latency matters (a small ONNX query encoder in the API), or scanned notices arrive (document OCR).
  Decided by: agent-proposed, awaiting owner review.

2026-11-03 Rate limiting (amended 2026-11-05 by "Bounded Redis retries": sign-in limits fail closed)
  Decision: a custom Redis sliding window (one Lua script, Redis clock) instead of slowapi: guest scans 10/min per IP, signed-in scans 30/min per user or API key, sign-in 5/min per IP (codes, passwords, MFA), assistant 10/min per user; 429 problem+json with Retry-After. Checks fail open when Redis is down, counted in medlens_ratelimit_checks_skipped_total. Client IPs come from Uvicorn, which trusts X-Forwarded-For only from FORWARDED_ALLOW_IPS; IPs are hashed in Redis keys. Rate limits are off in test settings except in their own tests.
  Why: slowapi's Redis storage is synchronous (it would block the event loop) and keys only by IP or user, not both per route.
  Alternatives rejected: slowapi; fastapi-limiter (fixed windows, extra dependency); failing closed (a Redis outage would stop scanning).
  Revisit when: abuse needs per-device or per-organization limits.
  Decided by: agent-proposed, awaiting owner review.

2026-11-03 MVP naming kept from the existing design (amended 2026-11-13 by "NAME_MISMATCH folded")
  Decision: reason codes keep their existing names (PACK_EXPIRED, BATCH_NOT_DECLARED, BATCH_SEEN_WIDELY, BLURRY/TOO_DARK/TOO_BRIGHT/TOO_SMALL) rather than the MVP examples (EXPIRED, BATCH_UNKNOWN, BATCH_SEEN_IN_MANY_STATES, PHOTO_UNCLEAR); the disclaimer is a stable code (AUTOMATED_ESTIMATE_NOT_A_LAB_TEST) plus English text; object storage stays S3/MinIO, not local disk; the manufacturer report is product x state x ISO week with cells under 5 suppressed.
  Why: clients translate stable codes (§1); the codes were already documented and tested.
  Alternatives rejected: renaming codes for the MVP.
  Revisit when: a client integration needs different codes (add aliases, never rename).
  Decided by: agent-proposed, awaiting owner review.

2026-11-04 Worker image and concurrency (amended by "Models on ONNX Runtime" below)
  Decision: the worker image downloads the embedding models at build time (HF_HOME=/opt/models) and runs offline (HF_HUB_OFFLINE); workers check at start that each model's output fits the configured vector dimension and run without a model that does not. Each worker container runs MEDLENS_QUEUE__WORKER_CONCURRENCY=2 pool processes, each loading both models (about 1 GB).
  Why: demos and deployments must not download about 1 GB at start; one process per CPU would exhaust memory.
  Alternatives rejected: downloading on first use; Celery's default concurrency.
  Revisit when: scaling out: load the image model only in scan workers and the text model only in ingestion workers.
  Decided by: owner.

2026-11-04 An unread product name is no evidence (amended 2026-11-16 by "Brand names read by OCR, and unregistered numbers on registered brands")
  Decision: when none of the registered brand name's words are found on the pack, the name_mismatch signal is unavailable (it lowers confidence) instead of a full mismatch; a partly read or misspelt name still scores as a mismatch. Tesseract also reads the inverted image, since packs often print names light on dark (replaced 2026-11-16 by a block-mode pass, which reads them where the inverted pass did not).
  Why: the first run on the real stack flagged a genuine pack SUSPICIOUS only because OCR could not read its white-on-blue name.
  Alternatives rejected: keeping a missing name as a mismatch (false positives on stylised packs).
  Revisit when: the OCR benchmark measures how often names are missed versus misspelt on counterfeits.
  Decided by: agent-proposed, awaiting owner review.

2026-11-04 Bounded Redis retries (accepted with amendments 2026-11-05)
  Decision: every Redis client (API, workers, rate limits, revocation, caches) uses short timeouts (socket 1 s, at most 2 s; connect 0.5 s, at most 1 s) and at most 3 retries (MEDLENS_REDIS__RETRIES, default 1) with 10-100 ms jittered backoff, on connection errors and timeouts only. When Redis is down, caches and scan and assistant limits fail open; sign-in limits (codes, passwords, MFA) fail closed with 503 and Retry-After 5 (medlens_ratelimit_unchecked_refusals_total), as one-time codes and login lockouts already did.
  Why: redis-py 8 retries 10 times by default; during an outage each call took about 3.3 s, so a Redis outage became an API outage. Now a failed call costs about 20 ms (worst case (retries + 1) x socket timeout). Unchecked sign-in attempts are what the limits exist to stop.
  Alternatives rejected: the library default (seconds per call during an outage); no retries (a single dropped connection fails a request); sign-in limits failing open (unlimited code and password guessing during an outage).
  Revisit when: Redis becomes highly available behind a proxy that needs longer failovers.
  Decided by: agent-proposed, owner-approved with amendments (max 3 retries, short timeouts, sign-in limits fail closed).

2026-11-04 Tracing and error reporting (accepted with amendments 2026-11-05)
  Decision: OpenTelemetry tracing is on only when MEDLENS_OBSERVABILITY__OTLP_ENDPOINT is set (OTLP/HTTP, parent-based ratio sampling, 0.1 by default) and instruments FastAPI, SQLAlchemy, Redis, httpx and Celery; log lines carry trace_id and span_id. Sentry is on only with MEDLENS_OBSERVABILITY__SENTRY_DSN, for errors only. No personal data leaves: every span passes RedactingSpanExporter (no client IPs, ports or user agents, no query strings, Redis commands without arguments, exceptions by type only, e-mail addresses, Nigerian phone numbers and tokens masked in all other text); every Sentry event passes before_send/before_breadcrumb scrubbing (request reduced to method and path, no user, headers, cookies or body; the same masking). HTTP client loggers (httpx, httpcore, urllib3) log warnings only, since they print full URLs. tests/unit/test_telemetry.py sends phone numbers, an e-mail address, a token, a client IP and a user agent through a traced, Sentry-enabled app and asserts none of them is exported.
  Why: §2 requires both; health data and phone numbers must not leave in traces or error reports.
  Alternatives rejected: Sentry performance tracing (two tracing systems); default Sentry and OpenTelemetry settings (client IPs, query strings, Redis arguments and exception text leave as they are); a named-entity PII detector on every span (cost on every request; patterns plus the rule that code never formats personal fields into messages).
  Revisit when: a hosted tracing backend is chosen (sampling and retention), or a field that holds names must be traced.
  Decided by: agent-proposed, owner-approved with amendments (off unless configured; a test that no PII is sent).

2026-11-04 Models on ONNX Runtime (accepted with amendments 2026-11-05)
  Decision: the worker image runs its three models on ONNX Runtime without torch: CLIP ViT-B/32 image tower (fp32), multilingual-e5-small (int8 weights, quantized per channel) and the reranker (fp32). The `models` build stage exports them with scripts/export_onnx.py and fails unless every sample's cosine similarity to the original is above 0.99 (reranker: score vectors above 0.99 and no score more than 0.01 apart). tests/models/test_onnx_equivalence.py repeats the check on the seed's chunks, questions and pack photos (`make onnx`, `make test-models`; a CI job with cached downloads): text minimum 0.9948, image 0.9938, reranker cosine 1.000000 with a largest difference of 0.000001. Dependency groups: `ml` (onnxruntime, tokenizers, LightGBM, scikit-learn; the worker image) and `ml-export` (torch CPU, sentence-transformers, onnx; the export stage and development only, never in the runtime image). Exports report their own model versions (clip-ViT-B-32@onnx, intfloat/multilingual-e5-small@onnx-int8-per-channel): vectors are compared only with vectors of the same version (visual matching and knowledge search both filter on it; workers publish their text model version so cached question embeddings of an older version are ignored), and the hourly backfill (`make embeddings`) re-embeds the rest. ONNX Runtime's telemetry is off (ORT_DISABLE_TELEMETRY). MEDLENS_EMBEDDINGS__ONNX_MEMORY_ARENA (default on) trades memory for speed: about 1.9 GB per pool process after a large batch with it on, 0.9 GB and 50-60% slower off.
  Why: the worker image drops torch (2.49 GB with models and Tesseract) and starts offline; per-channel int8 keeps e5 above 0.99 (per-tensor int8 measured 0.982) at a quarter of fp32's size.
  Alternatives rejected: torch in the worker image (larger image); per-tensor int8 for e5 (below 0.99); int8 for CLIP and the reranker (reranker scores drifted by up to 0.17); fp32 e5 (four times the size for no measurable gain over per-channel int8); exporting at first start (network at start-up, unverified exports).
  Revisit when: GPU inference or a larger model is needed; or memory per process matters more than latency (turn the arena off by default).
  Decided by: agent-proposed, owner-approved with amendments (equivalence test, cosine > 0.99). New dependencies approved by the owner 2026-11-05: onnx (ml-export only) and tokenizers (ml); both in the §2 table.

2026-11-04 Reranker (accepted 2026-11-05 under the owner's rule)
  Decision: cross-encoder/ms-marco-MiniLM-L-6-v2 (23M parameters, fp32 ONNX) reranks the top 20 fused results (MEDLENS_KNOWLEDGE__RERANK_CANDIDATES) in a worker (task medlens.knowledge.rerank, 5 s timeout); without a worker answer, results keep the fused order and say reranked: false. Owner's rule: MiniLM stays while its recall and MRR on the eval set are within 3 points of bge-reranker-base; otherwise bge. Evidence bar: with reranked results, the assistant gives the model only passages scoring at least MEDLENS_KNOWLEDGE__MIN_RERANK_SCORE (0.1) or naming the asked NAFDAC number, and answers weak_evidence without a model call when none qualify.
  Why: scripts/retrieval_eval.py on seed/eval_questions.csv (10 questions, 7 answerable, 2026-11-05): MiniLM, bge-reranker-base and the fused order without a reranker all reach recall@1, recall@3, recall@6 and MRR of 100, so MiniLM is within 3 points. The set is saturated (three documents) and cannot tell rankers apart; what differs is the evidence bar: MiniLM's best score is at least 0.962 for every answerable question and at most 0.018 for every unanswerable one, bge's 0.550 and 0.506 (at 0.1, bge would let 2 of 3 unanswerable questions through). Cosine similarity cannot separate them (0.80-0.92 for both). With the bar, abstain accuracy went from 1/3 to 3/3, answerable questions stayed 7/7. MiniLM is also about a twelfth of bge's size. Known weakness: on six hand-written pairs, every model missed a how-to question answered by a procedure.
  Alternatives rejected: bge-reranker-base (above; its int8 export also drifted by up to 0.17); mxbai-rerank-xsmall-v1 (weaker separation); no reranker (no usable evidence bar).
  Revisit when: the eval on real questions (`make retrieval-eval QUESTIONS=...`) puts MiniLM more than 3 points behind bge, or the bar's separating range closes; documents in other languages are ingested (a multilingual reranker such as bge-reranker-v2-m3).
  Decided by: agent-proposed, owner-approved by rule (numbers above).

2026-11-04 Caches (accepted with amendments 2026-11-05)
  Decision: every cache has a TTL, an invalidation on change, works with Redis down (reads miss, writes are skipped: tests for each) and keeps nothing user-specific in a shared key. Product facts (worker, 60 s, MEDLENS_VERIFICATION__PRODUCT_CACHE_SECONDS, including "not registered"): the key belongs to the products module, and every writer of product facts clears them after committing (the register import and the seed; products.cache.clear_product_facts). Question embeddings (API, a day): keyed by model name and the question's hash, each entry records its model version and is ignored when the workers run another. Assistant answers (an hour, MEDLENS_LLM__ANSWER_CACHE_SECONDS, cacheable routes only): content-addressed by model, prompt version, schema, token limit and the exact messages, so a changed or withdrawn document, a new prompt version or a caller who may see other documents gives another key; the question is scrubbed of contact details and nothing about the asker enters the key or the value; kill switch and feature flag are checked before the cache, budgets after, hits are counted but not metered. Hotspots (5 minutes): keyed by parameters and the caller's jurisdiction plus a generation that case decisions bump whenever a final verdict changes; new scans appear within the TTL. Permissions keep their version-based keys (Phase 2).
  Why: register lookups dominate scan database load; repeated questions should not cost model calls; a changed product, model or verdict must not be served stale.
  Alternatives rejected: TTL-only expiry (the earlier proposal: up to a minute of stale product facts, a day of question vectors from a replaced model); per-user answer caches (answers depend only on the question and the documents); invalidating hotspots on every scan (the cache would never hit).
  Revisit when: products get edit endpoints (they must call clear_product_facts or delete the product's key), or answers start depending on the asker's organization.
  Decided by: agent-proposed, owner-approved with amendments (TTL, invalidation, Redis down, no user data in shared keys).

2026-11-04 Assistant streaming (accepted 2026-11-05)
  Decision: POST /api/v1/assistant/ask/stream answers with server-sent events: status events (searching, retrieved, generating, checking_citations, retrying), keepalive comments every 10 s, then one answer event (the body of POST /assistant/ask) or one error event (problem+json). No answer text is sent before the citation check: when it fails, the final event is outcome insufficient_evidence with no answer, and the rejected text never left the server (tested). MEDLENS_KNOWLEDGE__ASSISTANT_STREAMING switches the endpoint off (404; clients use POST /assistant/ask).
  Why: "grounded or silent" (§5). The owner's condition (the final event can mark an answer invalid and replace it with insufficient_evidence) holds in its strictest form: there is never an unchecked answer to retract.
  Alternatives rejected: token streaming with a retraction event (clients would have shown text the check rejects); no streaming (clients wait 5-15 s with no feedback).
  Revisit when: citations can be checked incrementally, sentence by sentence.
  Decided by: agent-proposed, owner-approved (condition met; switch added).

2026-11-04 Synthetic reference images: tests only (amended 2026-11-05)
  Decision: the five drawn reference packs live in tests/fixtures/reference_images (scripts/make_test_packs.py), labelled synthetic in their file names (synthetic-*.jpg), their index (synthetic: yes) and the drawing itself ("SYNTHETIC TEST PACK"). They are used only by tests (the ONNX equivalence test), never seeded, never approved as genuine references and never part of an accuracy report (scripts/eval.py uses no reference images; /stats/accuracy counts only lab-confirmed cases). The seed adds no reference images and removes those an earlier seed approved (object keys under reference-images/seed/). Until manufacturers' images are approved through the review flow, the visual signal is unavailable in local and demo stacks, which lowers confidence but changes no verdict rule.
  Why: a drawing approved as a genuine reference would make the visual check compare scans with fiction, and any accuracy it produced would be meaningless.
  Alternatives rejected: approved synthetic references in the seed (the 2026-11-04 proposal); a database flag for synthetic images (they never reach the database outside tests).
  Revisit when: manufacturers upload real reference images.
  Decided by: owner (amendment of the agent's proposal).

2026-11-04 CI and audit (accepted with amendments 2026-11-05; amended 2026-11-16 by "Demo and CI tooling": the scan eval runs in the worker image)
  Decision: GitHub Actions runs lint and types; the tests with coverage (with the `ml` group, so the ONNX adapters run against tiny fixture models in tests/fixtures/onnx); `make audit` (pip-audit on the exported lock file with local version suffixes such as +cpu stripped, bandit on src at medium severity and above, excluding tests, migrations and scripts); the scan eval, failing below 90% accuracy; the ONNX equivalence job; and both image builds. CI holds no API keys (ANTHROPIC_API_KEY is set empty; the application's key defaults to none, so no model is called); tests marked `live` are skipped unless MEDLENS_LIVE_TESTS=1 and a key are set by hand, which CI never does; the evals use stand-in models. Model downloads are cached: the Hugging Face cache in the models job (keyed by the export script and the lock file), the Docker layer cache (gha, mode=max) for the worker image's export stage. Tests ignore the developer's .env. Alerts in docker/observability/alerts.yml and the Grafana dashboard cover Redis, revocation checks, scan backlog, latency and failures, dead letters, failed tasks, LLM budget and errors, and HTTP 5xx.
  Why: the Definition of Done, enforced on every push, without spending money or exposing secrets.
  Alternatives rejected: bandit at low severity (dozens of false positives on OpenAPI examples); pip-audit resolving the environment itself (it cannot resolve the CPU torch wheel); live model tests in CI (cost, flakiness, a secret in CI).
  Revisit when: the suite is split across jobs (combine coverage), images are pushed to a registry (add image scanning), or a nightly job with a budgeted key is wanted for live evals.
  Decided by: agent-proposed, owner-approved with amendments (no real keys, live tests skipped, downloads cached).

2026-11-12 No docs folder
  Decision: the docs/ folder is removed (owner, commit 7b319cb). Scoring is documented in verification/scoring.py and the decision log, RBAC in rbac/permissions.py, and the evaluation scripts carry their own usage and file formats in their docstrings. The tests that compared docs/rbac.md and docs/scoring.md with the code are removed; the code-to-code checks of the RBAC matrix stay.
  Why: one source of truth per subject, in the code that implements it.
  Alternatives rejected: keeping the Markdown copies (they drift; tests were needed only to stop that).
  Revisit when: external integrators need published documentation (generate it from the OpenAPI document and the code).
  Decided by: owner.

2026-11-12 Capacity: load test and sizing (accepted, provisional, 2026-11-12)
  Decision: scripts/load_test.py (`make load-test`) is the load test: open-loop Poisson arrivals from several client processes (one asyncio client saturates at about 70 requests/s), scenarios reads, scans and mixed, reporting throughput, statuses, latency percentiles, scan time-to-verdict and the scan queue's peak. Measured on an 8-core laptop with the client on the same machine: one API container (one Uvicorn process) serves about 100-120 simple requests/s (p50 15 ms below that), CPU-bound on its one core; one worker container (2 processes) about 1.5 scans/s (OCR dominates), 84% of scans answered within the 8 s fast path at 1 scan/s. An exhausted database pool now answers 503 with Retry-After 2 instead of 500 (medlens_db_pool_exhausted_total, alert MedLensDatabasePoolExhausted), and workers retry it as transient. The pool wait stays 10 s: at 2.5x capacity, 10 s kept about 117 successful requests/s and 3 s only 46/s. Sizing for 300,000 registered users (10% daily active, 2 scans and 3 lookups each, 15% of daily traffic in the peak hour, bursts 3x): about 7.5 scans/s and 30 requests/s, so 3 API containers and 6-7 worker containers (2 vCPU, 4 GB), autoscaled on scan queue depth.
  Why: capacity has to be measured, not assumed; the earlier 500 under overload looked like a bug and gave clients no back-off signal.
  Alternatives rejected: locust or k6 (dependencies outside §2; httpx and asyncio suffice); a shorter pool wait (lower goodput, measured).
  Conditions: the sizing is provisional and valid only until both are done: (1) the load test is repeated in a production-sized staging environment, with the client on separate machines, and its per-container numbers replace the laptop figures; (2) OCR time per scan is measured on real pack photos (the OCR benchmark, `make ocr-benchmark`) and the worker count is recalculated from it. Until then, launch capacity must not be planned on these numbers alone.
  Revisit when: either condition is met (update the numbers and the sizing, then drop "provisional"), or usage data replaces the assumptions. Load tests write real scans: never run them against a database holding real data (the 413 test scans of 2026-11-12, their outbox events, hotspot snapshots and photos were deleted from the local stack).
  Decided by: owner (accepted as provisional, with the two conditions); agent-proposed.

2026-11-12 Register fields and hand-typed register import (register check, Phase 1; accepted with changes 2026-11-13)
  Decision: products carry the register (Greenbook) entry: brand_name; active_ingredients, a normalised JSONB list of {name, strength_value, strength_unit} parsed from the register's own generic_name and strength (kept as written; "Artemether; Lumefantrine" / "20 mg; 120 mg" gives two ingredients); dosage_form; nafdac_number (unique); the registration holder in the existing manufacturer_name and manufacturer_org_id columns (not renamed: same meaning, 29 references); registration_date, registration_expires_on, registration_status (active, expired, suspended, revoked); source_url and retrieved_on (migration 0015, upgrade and downgrade). products/register.py normalises NAFDAC numbers, strengths (mg/g/mcg as mg, mL/L as mL, IU, %, per-volume and per-dose concentrations compared per unit: "125 mg/5 mL" equals "25 mg/mL"), dosage-form families, ingredient names (salt and hydrate suffixes, spelling and synonym variants; a salt that is the ingredient stays whole) and company names. `make greenbook-add-rows FILE=... [CONFIRM=1]` (seed/register_import.py; named `make import-greenbook` until 2026-11-13) validates every row (format, required fields, duplicates, dates in order and not in the future, status consistent with the expiry date when retrieved, source_url an https://greenbook.nafdac.gov.ng page, ingredients and strengths pairing up), prints added / changed (field by field) / unchanged / invalid (with reasons) / in the register but not in the file, and applies only with CONFIRM=1 and no invalid row (all or nothing), audited as register.imported, clearing cached product facts. The import never deletes a registration (set suspended or revoked) and never sets the holder's organisation link (only an approved product claim does). The snapshot and seed import stay lenient (a row whose ingredients do not parse imports with an empty list); the hand-typed import refuses it. seed/greenbook_manual.csv is the hand-entry file (two worked rows from the committed sample). Nothing is fetched from greenbook.nafdac.gov.ng.
  Why: the register check (Phases 2-3) compares pack and register field by field, which needs structured, normalised register data and a reviewable way to enter it by hand.
  Alternatives rejected: renaming the holder columns (churn without a behaviour change); deleting products missing from a hand-typed file (it is a partial list); applying the valid rows of a file with invalid ones (a half-applied file is hard to reason about, as with batch CSVs); linking the holder organisation from the file (bypasses the claim review that grants batch and image rights).
  Revisit when: NAFDAC publishes an API or data terms (replace hand entry), or Phase 3 shows the normalisation rules too strict or too loose.
  Decided by: agent-proposed, owner-approved 2026-11-13 with changes: the command names, rows recorded as manual or snapshot ("Register sources and command names"), GTINs with their source ("Cloned barcodes").

2026-11-12 Postgres image: pinned PostGIS and pgvector builds (accepted with a condition 2026-11-13)
  Decision: docker/postgres/Dockerfile installs pgvector 0.8.7-1.pgdg13+1 and PostGIS 3.7.0+dfsg-1.pgdg13+1 from the PostgreSQL apt repository's long-term archive (apt-archive.postgresql.org) instead of the repository's current builds.
  Why: on 2026-11-12 the repository's current builds were compiled against PostgreSQL 17.12, which neither the repository nor the official image (17.11) had yet: pgvector would not install and PostGIS would not load ("undefined symbol: heap_datum_check"). Every image build, the test suite's included, failed; the pinned builds are the ones the image used before.
  Alternatives rejected: compiling pgvector from source (build tools in the image, slower builds); waiting for the repository to catch up (CI and new machines broken meanwhile).
  Condition (owner): the pins are updated for every PostgreSQL, PostGIS or pgvector security release, by hand: Dependabot (.github/dependabot.yml, weekly) watches the Docker base images (postgres, python and uv in the Dockerfiles, the compose images including MinIO's digest) and GitHub Actions, but not apt package versions. The root Dockerfile names its base images in FROM instead of build args, so Dependabot can update them.
  Revisit when: the official postgres image is 17.12 or newer (remove the pins and install from the repository again), or a security release of PostgreSQL, PostGIS or pgvector (update the pins).
  Decided by: agent-proposed, owner-approved 2026-11-13 with the security-release condition and Dependabot.

2026-11-13 Reading the register fields on the pack (register check, Phase 2; accepted with changes 2026-11-13)
  Decision: the pipeline reads active ingredients, strengths, the dosage-form family, company names and the manufacture date from the OCR text (verification/pack_details.py, extraction.py), each with source and confidence, after the NAFDAC number identified the product. Ingredients only by dictionary (about 150 common names plus the registration's own; spelling, salt and synonym variants normalised); strengths only from lines naming an ingredient and not giving dosing instructions ("Each 5 ml contains" turns amounts into concentrations); a dosage form only when one family is named at least twice as often as any other; companies only after a label (Manufactured by, Marketed by, Registration holder); manufacture dates after MFG/MFD labels and from GS1 AI 11. OCR now runs whenever MEDLENS_VERIFICATION__READ_REGISTER_FIELDS is on (default), even when the barcode identified the pack. The vision model is never called for these fields: prompt pack_extraction v2 lets it return them alongside the identity fields when it runs anyway, through the same normalisers, confidence capped at 0.8. Golden fixtures: tests/fixtures/pack_text (13 texts, unreadable and ambiguous ones included). Amended 2026-11-13: each field's confidence is the OCR engine's own for the lines it was read from (the lowest; OcrResult.lines, Tesseract's mean word confidence per line), and the manufacture date's for its line; a line the engine did not measure takes the whole text's confidence. This replaces fixed discounts of the page's confidence (ingredients 0.85, strengths 0.8, dosage form and companies 0.75), which were guesses and, under the owner's 0.85 bar for counting a mismatch, would have kept every OCR-read mismatch from counting. Fields from the vision model stay capped at 0.8, so they never count as mismatches.
  Why: the register check needs these fields; reading them conservatively keeps OCR errors from becoming mismatches.
  Alternatives rejected: calling the vision model for the register fields (cost on every scan, and the LLM stays limited to identity fields); free-text guessing of ingredient names (misreads would become mismatches).
  Revisit when: the OCR benchmark on real photos shows how often these fields are read and misread (it also costs OCR time on barcode-identified packs: about 1 s of worker CPU).
  Decided by: agent-proposed, owner-approved 2026-11-13 with the amendment (measured line confidence, the owner's choice).

2026-11-13 Register-check signals and weights (register check, Phase 3; accepted with changes 2026-11-13)
  Decision: after the match, check_register (verification/register_check.py) compares pack and registration per field: product_name, active_ingredients (every ingredient read must be registered; reading only some is a match), strength (every strength read equals a registered one or their total, per unit), dosage_form (same family), holder (shares the holder's distinctive name word), registration_window (manufacture date from the pack, else the declared batch's, within registration date and expiry); each matched, mismatched, unread or not_in_register with both values and the reading's confidence, stored as scans.signals.register_check and shown to regulators and platform admins only (analysis.register_check). A mismatch counts only when the pack's value was read with confidence of at least 0.85 (MIN_MISMATCH_CONFIDENCE; a holder-declared batch date counts as 1.0); below that it is shown with counted: false (not_counted_because read_with_low_confidence) and scored as unread. Signals ingredient_mismatch 0.60 (alone makes a pack high priority and opens a case), strength_mismatch 0.50 (SUSPICIOUS), dosage_form_mismatch 0.25, holder_mismatch 0.10 and registered_after_or_lapsed_at_manufacture 0.25 (1 counted mismatch, 0 matched, unavailable otherwise: an unread field lowers confidence, never raises risk) are scored with MEDLENS_VERIFICATION__REGISTER_CHECK_SCORING, on by default since 2026-11-13 (scorer weighted-rules-v3). name_mismatch stays at 0.30 and so does the registration-status hard rule. Consumers get one coarse reason, DETAILS_DO_NOT_MATCH_REGISTER, for any register mismatch, the name included ("NAME_MISMATCH folded").
  Evidence before switching on (owner's condition): scripts/eval.py in the worker image (Tesseract), both scorings off and then on: no genuine pack changed verdict (7 of 7 LIKELY_GENUINE); strength_mismatch.jpg became SUSPICIOUS (strength line read at 0.935, risk 0.5) and seed/test_packs/expected.csv now says so; cloned_barcode.jpg became SUSPICIOUS (0.6). Accuracy with both on: 19 of 20; the miss, brand_wrong_number.jpg (UNREGISTERED instead of SUSPICIOUS), is the same with scoring off, an existing miss of the OCR path. The CI eval job now installs Tesseract, as the worker image has it.
  Why: a pack whose ingredients or strength contradict its registration is strong counterfeit evidence; the coarse reason keeps the check from teaching counterfeiters which field to fix; the confidence bar keeps reading errors from raising risk.
  Alternatives rejected: per-field consumer reasons (a guide for counterfeiters); a missing or unsure field as a mismatch (OCR misses would flag genuine packs); the proposed 0.30 for dosage form and registration window (owner: 0.25).
  Threshold: the 0.85 bars (register fields here, the NAFDAC number for the barcode check) are provisional and will be recalibrated after the real-photo OCR benchmark (`make ocr-benchmark`), against how Tesseract's line confidence relates to misreads. Until then, medlens_scan_signals_held_back_total{signal, reason} (workers) counts every mismatch a guard kept out of the score, per signal, so the cost of the bar is visible (added 2026-11-16).
  Revisit when: lab-confirmed cases allow fitting the weights, or the real-photo OCR benchmark is in (recalibrate the 0.85 bars, with the held-back counts).
  Decided by: agent-proposed, owner-approved 2026-11-13 with changes (dosage form and registration window 0.25; the 0.85 confidence bar; switched on after the eval).

2026-11-13 Batches and reference images tied to the registration holder (register check, Phase 4; accepted 2026-11-13)
  Decision: the existing flows are unchanged; besides the registration holder (linked by an approved product claim), organisations the holder authorises can declare batches and upload reference images for a product. A platform admin records the authorisation (POST /products/{nafdac}/authorizations, revoke with POST .../{id}/revoke; product_authorizations, migration 0016; audited; the holder and platform admins can list them). An authorisation needs a linked holder and a verified organisation; the authorised organisation still needs the batch:write or reference_image:write permission. Writes to products without a holder link keep working (platform admins) and are logged (products.no_holder_link). Suspended and revoked registrations keep their batches and images, flagged registration_inactive in product, batch and reference-image responses and the manufacturer report.
  Why: batches and reference images change what the verdict trusts, so they must come from the holder or someone it vouches for.
  Alternatives rejected: holders recording authorisations themselves (an admin checks the holder's evidence, as with claims); deleting or hiding batches of suspended registrations (they are evidence).
  Revisit when: holders onboard at volume (let holder admins request authorisations for admin approval).
  Decided by: agent-proposed, owner-approved 2026-11-13.

2026-11-13 Register source on scan results (register check, Phase 5; accepted 2026-11-13)
  Decision: every scan result's product shows source_url, retrieved_on and the notice "Registration data from the NAFDAC Greenbook, retrieved <date>. Verify on greenbook.nafdac.gov.ng."; regulators and platform admins also get analysis.register_check. The demo scans seed/test_packs/strength_mismatch.jpg (registered 125 mg/5 mL, printed 250 mg/5 ml) and prints the regulator's register check. The README documents the data sources, the refresh procedure and the limits.
  Why: the register is a local copy; users must know how current it is and where to verify.
  Alternatives rejected: a live Greenbook lookup per scan (excluded: no access to the site; availability and terms).
  Revisit when: NAFDAC offers an API.
  Decided by: agent-proposed, owner-approved 2026-11-13.

2026-11-13 Cloned barcodes (accepted with changes 2026-11-13)
  Decision: a product's barcodes are rows of product_gtins (migration 0017: a 14-digit GS1 GTIN, unique; its product; its source, register or manufacturer), entered through the hand-typed register file's gtin column ("; "-separated, check digits verified) and gtin_source column (required with any GTIN: register for an official listing, manufacturer for the holder's own declaration, typed in by an admin). A GTIN on two products, in the file or already registered, makes the row invalid; with the column, an empty cell clears the product's GTINs; files without it leave them alone. GTINs are public on GET /products (printed on every pack). The register check's barcode field: the GTIN in the pack's barcode belongs to the product the NAFDAC number identifies (matched), to another registered product (mismatched: a cloned barcode), to none (not_in_register), or there is no barcode (unread); regulators see belongs_to, mapping_source and, for another product, its holder and same_holder. A weighted signal, not a hard rule: barcode_product_mismatch 0.60 (another holder's product: alone it makes a pack high priority, which opens a case); barcode_same_holder_mismatch 0.25 (the same holder's other product, by the register's normalised holder names: likely a re-registration; alone below the suspicious threshold, and no consumer reason). Owner's guards: the check counts only when the GTIN came from a decoded barcode and the printed NAFDAC number, the one that identified the product, was read with confidence of at least 0.85; otherwise it is shown with counted: false and not_counted_because gtin_not_from_barcode or nafdac_number_not_read_confidently, and scored as unread. Scored with MEDLENS_VERIFICATION__BARCODE_CHECK_SCORING, on by default since 2026-11-13 (scorer version suffix "+barcode"); consumers see only DETAILS_DO_NOT_MATCH_REGISTER. Eval (seed/test_packs, synthetic GTINs in seed/test_packs/gtins.csv, eval and tests only, never seeded): cloned_barcode.jpg (Augmentin printed, Emzor's GTIN) SUSPICIOUS at 0.6; barcode_same_holder.jpg (Zinnat's GTIN, same holder GSK) LIKELY_GENUINE at 0.25 (amended 2026-11-16: the NAFDAC number now takes its own line's OCR confidence, 0.945 on this pack, instead of the page average, which noise elsewhere had pulled to 0.832 and below the guard; the drawing is unchanged). An end-to-end test covers the 0.25 path (tests/integration/test_scans_api.py). The 0.85 guard is provisional: see the register-check entry (recalibration after the real-photo OCR benchmark; held-back counts per signal).
  Why: copying a genuine product's barcode onto a counterfeit is cheap and invisible to a buyer; a holder re-registering a product can briefly share a GTIN, hence the weaker same-holder signal and no hard rule.
  Alternatives rejected: a hard rule (re-registrations until the register is corrected); learning GTINs from scans (counterfeits would teach the register their barcodes); a GTIN array on products (no source per mapping); comparing holders by organisation link (cached product facts would keep a stale link for up to 60 s after a claim approval; the register's holder name is authoritative).
  Revisit when: holders declare GTINs at volume (a holder endpoint, with review as for claims), or cloned-barcode cases turn out to be re-registrations across holders.
  Decided by: agent-proposed, owner-approved 2026-11-13 with changes (the two guards, 0.25 for the same holder, the mapping's source shown to regulators).

2026-11-13 Demo-run follow-ups (accepted 2026-11-13, item 3 with changes)
  Decision: (1) the demo makes five flagged scans of the demo manufacturer's product (Emzor, expired batch, five guests in Lagos), so the manufacturer report shows a row (cells under 5 stay suppressed). (2) Hotspot clusters list top_unregistered_numbers: the NAFDAC numbers read from (or typed for) their UNREGISTERED scans, most frequent first; included for every cluster, not only when top_products is empty (a cluster can mix both). (3) The assistant's degraded replies (AI off, over budget, model unavailable or failing) show only the passages that clear the evidence bar (reranker score at least MEDLENS_KNOWLEDGE__MIN_RERANK_SCORE or naming the asked NAFDAC number): the others are dropped, not marked. With AI off and none left, the reply is insufficient_evidence with reason no_relevant_documents (with AI on it stays weak_evidence, no model call). Every question logs how many passages the bar dropped (assistant.evidence_bar: candidates, kept, dropped). Platform admins may send include_low_relevance (403 for anyone else) to get the dropped passages in low_relevance_results, for debugging. (4) Flower starts only with a compose profile (flower, or observability).
  Why: findings of the 2026-11-12 demo run (owner).
  Alternatives rejected: marking low-relevance passages instead of dropping them (they are not evidence; the search endpoint still lists every result with its score).
  Revisit when: regulators need the full result list in degraded mode (use GET /knowledge/search).
  Decided by: owner (the requests; items 1, 2 and 4 accepted as built, item 3 with the owner's changes: no_relevant_documents, the admin debug option, the log).

2026-11-13 Register sources and command names (accepted with changes 2026-11-16)
  Decision: products.register_source records which source last wrote each register entry: snapshot (a checksum-verified Greenbook snapshot, or the seed's committed sample of one) or manual (the hand-typed register file). Migration 0017 sets existing rows to snapshot, except those a hand-typed import added or changed (from the audit log's register.imported entries). Commands: `make greenbook-import-snapshot` (renamed from `make greenbook-import`) and `make greenbook-add-rows` (renamed from `make import-greenbook`). Owner's rule (2026-11-16), one function for both imports and the seed (seed/greenbook.py incoming_wins, also enforced in the upsert's SQL): between a snapshot row and a hand-typed row of the same product, the one with the most recent retrieved_on wins; on the same day the snapshot wins; rows from the same source refresh each other as before; a row without a retrieval date loses. Both commands report first and apply only with CONFIRM=1 (the snapshot import now too: it used to apply at once): the report lists every conflicting field between a snapshot row and a hand-typed row, with both values, both retrieval dates and the winner. A hand-typed row older than the stored snapshot row is not applied (superseded; its GTINs still are, as snapshots carry none). A snapshot never deletes a hand-typed row, nor anything else. Tested: a newer snapshot suspending a hand-typed product applies; an older one keeps the hand-typed row; a same-day tie goes to the snapshot; a hand-typed-only row survives; the hand-typed report lists the conflicting fields before CONFIRM=1 (tests/integration/test_register_import.py).
  Why: owner's rule; the most recent reading of the register is the best one, whoever typed it, and a regulator's suspension in a newer snapshot must not be blocked by an old hand-typed row.
  Alternatives rejected: rows listed in the hand-typed file becoming manual and immune to snapshots (the agent's proposal of 2026-11-13, rejected by the owner: a newer snapshot could never correct them, a suspension included); a snapshot removing rows it no longer lists (nothing deletes products: scans and cases refer to them).
  Revisit when: register refreshes are automated (the CONFIRM=1 step of the snapshot import then needs another review gate), NAFDAC offers an API, or retrieval dates prove unreliable (hand-typed rows dated by when they were typed rather than read).
  Decided by: owner (the rule and the names); report-then-CONFIRM for the snapshot import agent-proposed, owner-approved 2026-11-16.

2026-11-13 NAME_MISMATCH folded
  Decision: a product name that does not match the registration is reported to clients as DETAILS_DO_NOT_MATCH_REGISTER, like the other register mismatches; NAME_MISMATCH is no longer emitted. Scans stored with it are shown with the new code (verification/codes.py current_reason_codes, in scan responses); the cases API, for regulators, shows stored codes as they are. The name_mismatch signal and its weight (0.30) are unchanged, and regulators keep the per-field detail (analysis.register_check, the signals). CHANGELOG.md records it.
  Why: one coarse reason for every register mismatch does not teach counterfeiters which field to fix; no external clients exist yet, so no transition period.
  Alternatives rejected: keeping NAME_MISMATCH (a per-field hint); an alias period (no clients).
  Revisit when: clients integrate (from then on, add codes; never rename).
  Decided by: owner.

2026-11-16 Brand names read by OCR, and unregistered numbers on registered brands (accepted with changes 2026-11-16)
  Decision: (1) Root cause of brand_wrong_number.jpg coming out UNREGISTERED: Tesseract's sparse-text mode (--psm 11) skipped every brand name printed light on a dark band, in the normal and the inverted image alike; with the identity fields read, the vision model is not asked, so no name reached the matcher and the clearly read unknown number gave UNREGISTERED. The adapter now reads the greyscale image in sparse-text mode and in block mode (--psm 6), which replaces the inverted pass: on the 20 eval packs block mode added the brand name on 18, the inverted pass only noise, at the same cost (about 0.5 s per pass; OCR time per scan unchanged). (2) The NAFDAC number takes the OCR confidence of its own line, like the register fields, instead of the page average that noise lines pull down. (3) A legible NAFDAC number (confidence at least min_field_confidence, 0.6) that is in no registration, on a pack whose brand matches a registered product with a score of at least 0.9 (brand_match_threshold, strict; the general name match stays 0.8), is SUSPICIOUS and high priority (opens a case), reason NUMBER_DOES_NOT_MATCH_BRAND for regulators (consumers see DETAILS_DO_NOT_MATCH_REGISTER), and the scan is linked to that product, so it counts in hotspots and in its manufacturer's report. Below 0.9 the pack stays UNREGISTERED. Owner's change: the match rests on the brand name only, never on the generic name alone: besides the name search's score, the brand's own words (its distinctive words without the product's generic-name words and dictionary ingredients, extraction.brand_presence) must be on the pack at 0.9 or more, and a brand with no word of its own ("Paracetamol Caplets BP") never triggers the rule (tested with two products sharing a generic name, in the pipeline and through the SQL name search). The OCR mode is selectable: MEDLENS_VERIFICATION__OCR_MODE sparse_block (default) or sparse_inverted (the previous passes). The NAFDAC number's confidence is the lowest confidence of its own words (OcrResult.words), so a clearly read label on the same line cannot lift a doubtful number; unmeasured, its line's, else the page's (tested). On the eval packs the numbers read at 0.89 to 0.96. A number registered to another product keeps NAFDAC_NUMBER_MISMATCH. Scan eval (worker image, Tesseract, both scorings on): 20 of 20 (19 of 20 before); brand_wrong_number.jpg SUSPICIOUS at 0.6, unrelated names (unregistered_2.jpg, Malarex Plus) UNREGISTERED. Tests: pipeline thresholds (0.95, 0.9, 0.89, 0.8), an unrelated name, a name without a number, and an end-to-end test through the API, the worker, hotspots and the manufacturer report.
  Why: a made-up number on a registered brand's pack is a counterfeit pattern, not an unknown product; a strict threshold keeps a loose name match from accusing a pack; the coarse consumer code teaches counterfeiters nothing.
  Alternatives rejected: a third OCR pass (block mode on top of both earlier passes: 50% more OCR time on the slowest stage); asking the vision model for the name whenever the number is unregistered (cost, and nothing without AI); the general 0.8 name threshold (too loose to accuse); a separate consumer code (a hint for counterfeiters).
  Revisit when: the real-photo OCR benchmark is in: recalibrate the 0.9 brand threshold (like the 0.85 bars) and check whether block mode misreads real packs, or the inverted pass reading names block mode misses; or regulators find NUMBER_DOES_NOT_MATCH_BRAND cases that are genuine new registrations missing from the register copy (refresh the register).
  Decided by: owner (the rule and the reason); the 0.9 threshold, the OCR change and the NAFDAC number's confidence agent-proposed, owner-approved 2026-11-16 with changes (brand words only, the previous OCR mode kept selectable, the number's own words decide).

2026-11-16 Demo and CI tooling
  Decision: (1) CI runs the scan eval inside the worker image (`make eval-image`, built from the images job's layer cache), so it reads the packs with production's Tesseract build; `make eval-image` does the same locally. (2) The Grafana dashboard's Scans row shows "Signals held back by a guard (1h)" per signal (medlens_scan_signals_held_back_total); rows now wrap at four panels. (3) The demo loads the test packs' synthetic barcodes (seed/test_packs/gtins.csv) with medlens.seed.demo_gtins, which refuses any environment but local and any row not marked synthetic, and shows the unregistered number on a registered brand, a cloned barcode and the same holder's barcode. This is not the seed: `make seed` loads no synthetic data (as for reference images). (4) `make demo-reset` (medlens.seed.demo_reset) deletes the demo's scans, their cases and lab-result labels, scan photos, hotspot snapshots, idempotency keys, the outbox, failed tasks and the Celery queues, and bumps the hotspot cache generation; it refuses any environment but local and only reports without CONFIRM=1. It keeps products, users, sessions, documents, the model-call ledger and the audit log (append-only). Never run by the agent. (5) The demo keeps staff refresh tokens in .demo/sessions (mode 600) and refreshes them on the next run instead of signing in again (refreshes do not count against the sign-in limit, which is unchanged); the staff logins are reset, and the sessions dropped, only when a saved session no longer works. Consumers still sign in each run (a new consumer each time: duplicate detection). The password is never printed or put on a command line: the demo prints its file, and the seed reads it with --staff-password-file.
  Why: owner's follow-ups to the 2026-11-16 demo run.
  Alternatives rejected: Tesseract installed on the CI runner (another version than production); the demo barcodes in `make seed` (synthetic data would reach every seeded database); raising the sign-in limit for the demo.
  Revisit when: CI's worker image build becomes the slow step (share the image between jobs), or real holder-declared GTINs replace the synthetic demo ones.
  Decided by: owner (the requests); details agent-proposed, awaiting owner review.

2026-11-18 Switched LLM provider from Anthropic to Gemini (free tier); refusal fallback replaced by a client-side Gemini fallback chain
  Decision: Google's Gemini API is the only LLM provider, through its official Python SDK (google-genai 3.5, `from google import genai`; API shapes checked against the installed package: GenerateContentConfig.system_instruction, response_mime_type + response_json_schema, ThinkingConfig.thinking_level, Part.from_bytes for images, HttpOptions(timeout in ms, retry_options=HttpRetryOptions(attempts=1))). The anthropic SDK and every Anthropic call are removed; only ai/gateway/providers.py imports the SDK. Settings: MEDLENS_LLM__GEMINI_API_KEY (secret; unset: the SDK reads GEMINI_API_KEY / GOOGLE_API_KEY); MODEL_FAST gemini-3.5-flash-lite, MODEL_BALANCED gemini-3.8-flash; MEDLENS_LLM__FALLBACK_MODELS (JSON, tier to ordered backups; default fast: gemini-3.8-flash, balanced: gemini-4-hydrogen); PRICES keeps its shape, every primary and fallback model must be priced (startup error naming the model and tier), defaults 0 (free tier); MEDLENS_LLM__ANTHROPIC_API_KEY and REFUSAL_FALLBACK removed. The gateway tries the tier's chain in order, each model behind its own circuit breaker: transient errors (timeouts, connection errors, 408, 5xx) retry the same model up to MAX_RETRIES with full-jitter exponential backoff, then move on; 429, safety blocks (blocked prompt, a safety-type finish reason) and empty answers move to the next model at once (blocks do not trip the breaker); other failures move on too; the budget is checked again before every switch, this call's spend included, and stops the chain; when every model fails the feature's non-AI fallback answers (assistant: degraded search results; pack reading: OCR only). Logs name the models tried, each switch's reason and the model that answered, never prompt text, images or personal data; metric medlens_llm_fallbacks_total{route, reason}; llm_calls records the requested and the answering model. The answer cache keys on the answering model and looks up the chain in order. Effort maps to thinking_level (low, medium, high); thinking tokens are billed as output; cache_write is 0 (Gemini caches prefixes implicitly). The SDK's retries are off (the gateway decides), and automatic continuation is off (one response per call). tenacity is pinned to >=9.1.2,<9.2 because google-genai 3.5 requires <9.2.0 (the SMS adapter's wait_exponential_jitter now uses initial=0.2, max=2, jitter=0.2). Supersedes "LLM gateway behaviour" (2026-11-03: Anthropic SDK retries, tiers, server-side refusal fallback) and the provider rows of the §2 stack table (this file's §2 is left as written; this entry overrides it).
  Why: owner's decision to use Gemini's free tier.
  Alternatives rejected: LiteLLM in front of both providers (an extra dependency for one provider); the SDK's own retries (they would retry 429s and stack with ours); moving to the next model on invalid JSON (kept as before: one repair turn, then the non-AI fallback).
  Risks: (1) Data: on the free tier Google may use prompts and answers to improve its products, and human reviewers may read them (Gemini API Additional Terms, "Unpaid Services"); pack photos and regulator-only documents would be included. Use a billed project before real data, and keep AI off (the default) until then. (2) A daily budget at price 0 never trips: free-tier quotas (429s, then the fallback chain, then the non-AI fallback) are the real limit. (3) Not verified per model: which thinking levels each model accepts (an unsupported one fails with HTTP 400 and moves to the next model).
  Revisit when: billing is enabled (set real prices and the budget), the free tier's terms or quotas change, or a model in the chain is deprecated (ai.google.dev/gemini-api/docs/deprecations).
  Decided by: owner (provider, models, fallback rules); implementation agent-proposed, awaiting owner review.

2026-11-18 Gemini live check: AI on, overloaded models skipped, thinking headroom
  Decision: (1) With MEDLENS_LLM__ENABLED=true, the API and the workers require a Gemini key at startup (MEDLENS_LLM__GEMINI_API_KEY, or the SDK's GEMINI_API_KEY / GOOGLE_API_KEY; providers.require_key) and stop with a clear message without one, instead of failing every call; with AI on they log the model chains ("llm.enabled"). The local .env has AI on. (2) HTTP 503 ("This model is currently experiencing high demand") moves to the tier's next model at once (FailureKind.overloaded), like a rate limit, instead of being retried; 500, 502, 504 and timeouts are still retried on the same model. (3) Thinking tokens count against Gemini's max_output_tokens: each request asks for the route's answer limit plus a thinking headroom (low 1024, medium 4096, high 8192 tokens).
  Why: the first live calls (2026-11-18, the owner's key): all three model ids answer and every thinking level is accepted; pack extraction works on gemini-3.5-flash-lite; but gemini-3.8-flash and gemini-4-hydrogen returned 503 (high demand) and 504, and retrying them made one assistant question wait two to three minutes before its fallback (now about 40 s); and high thinking used 246 of 256 output tokens, cutting the JSON answer off.
  Alternatives rejected: retrying 503s (adds waiting on an overloaded model); a startup error inside LLMSettings (tests and scripts build enabled settings without a key); a fixed larger token limit (wasteful on low thinking).
  Revisit when: the balanced models' availability on the free tier improves or worsens (consider gemini-3.5-flash-lite as the balanced tier's last fallback), or billing is enabled.
  Decided by: owner (fixes 1 and 3, AI on); details agent-proposed, awaiting owner review.

2026-11-18 E-mail channel for staff (overrides §1 for these messages)
  Decision: MedLens sends e-mail, for staff only: sign-up verification codes, password-reset codes, codes to add an address to an account, and invitations sent to an address. Nothing else (no notifications, no marketing), and consumers still sign in by SMS code only. Delivery is SMTP through any provider's server (stdlib smtplib in a worker thread, no new dependency; MEDLENS_EMAIL__*): a timeout, three attempts with jittered backoff on temporary failures (network errors, 4xx replies), no retry for refused recipients, a circuit breaker, and a console provider for local work (refused in production, as is SMTP without TLS). Flows: POST /auth/email/register (address and password; the same answer whether or not the address is registered; a verified account is never touched; an unverified one takes the latest password) and /auth/email/verify (the code signs the account in); password sign-in needs a verified address (users.email_verified_at, migration 0018: existing e-mail accounts, made by the seed or administrators, count as verified); /auth/password/forgot and /reset (same answer for any address; ends every session; also verifies the address); /users/me/email and /verify (a phone account adds a verified address; an address another account uses gets no code); invitations to an address are e-mailed with their token, and only a verified address can accept them. Codes: 6 digits, stored as keyed hashes in Redis per purpose, 15 minutes (MEDLENS_AUTH__EMAIL_CODE_TTL_SECONDS), five attempts; every endpoint is under the sign-in rate limit; mail trouble answers 503 with Retry-After.
  Why: owner's decision (the "Gap"): staff, regulators and manufacturers expect e-mail sign-up and password recovery; e-mail accounts used to exist only through the seed.
  Alternatives rejected: a provider's HTTP API (ties MedLens to one provider; SMTP works with all of them); invitations by phone only (owner chose e-mail); sending invitation tokens only to the inviter (kept as well: the inviter still gets the token once).
  Revisit when: a provider's delivery webhooks are needed (bounces, complaints), or consumers need e-mail.
  Decided by: owner (e-mail as a channel, SMTP); flows and limits agent-proposed, awaiting owner review.

2026-11-19 Accounts: consumers sign themselves up, staff are invited (Phase 1 of 4)
  Decision: (1) Consumers sign up and in with a 6-digit code, by SMS or by e-mail (POST /auth/email-otp/request and /verify; the account, with a verified address, is created on first sign-in). (2) Staff never sign in with a code: a staff account (any organization membership, whatever its status, or a global role other than consumer and health_worker; AuthRepository.is_staff) gets no SMS or e-mail code (the same answer) and an earlier code is refused (403). (3) Every staff account needs MFA (TOTP), not only regulators and platform admins. (4) Open staff sign-up (POST /auth/email/register, /verify) is removed: a staff account always belongs to an organization with a role, through the public registration form or an invitation. (5) The registration form (POST /organizations/register, rate-limited) takes the organization (pharmacy, PPMV, clinic, manufacturer or distributor; licence number required: PCN premises licence, NAFDAC or CAC) and its first administrator (name, address, password); the address is verified with an e-mailed code (/organizations/register/verify, which answers with the MFA enrolment challenge); the organization stays pending_verification and grants nothing until a platform admin checks the licence. An address that already has an account gets no new account or organization (the same answer). (6) POST /organizations is for platform admins only (regulators, or organizations they set up for others). Supersedes "Invitations without messaging" (2026-11-03) and the sign-up parts of "E-mail channel for staff" (2026-11-18).
  Why: owner's decisions: invitation-only staff blocks spam accounts and account probing; thousands of pharmacies cannot be created by hand, so they register themselves and wait for verification; pharmacists, manufacturers and regulators all see scan data and cases, so all need MFA; consumers may prefer e-mail to SMS. The code review found two gaps this closes: any signed-in user could create an organization and become its administrator, and a staff member with a phone number could sign in by SMS code without a password or MFA.
  Alternatives rejected: open staff sign-up with no rights until invited (spam and probing); organizations created only by administrators (does not scale to thousands of pharmacies); MFA for privileged roles only.
  Revisit when: Phases 2-4 land (first-admin bootstrap, one-link invitations, recovery codes and user administration, a seed without users), or the registration form needs bot protection beyond rate limits (a CAPTCHA).
  Decided by: owner (all five decisions, consumer e-mail sign-in); details agent-proposed, awaiting owner review.

2026-11-19 Accounts: invitations and the first platform admin (Phase 2 of 4)
  Decision: (1) Invitations go to e-mail addresses only (phone invitations removed: staff sign in by e-mail) and are e-mailed with a link, <MEDLENS_APP__FRONTEND_URL>/invitations/<token>, or with the code when no frontend URL is set; the inviter still gets the token once. (2) One link for everyone: GET /invitations/{token} (public, rate-limited) shows the organization, role, masked address and whether the address has an account; POST /invitations/{token}/accept-new creates the account (name and password, checked like every password) with the address verified (receiving the invitation proves it), joins with the role and answers with the MFA enrolment challenge; an address that has an account answers 409 (sign in and accept). (3) POST /invitations/accept (signed in, verified address) answers {organization_id, role, signed_out}: an account without a password must set one; an account that becomes staff here (a consumer) has every session ended in the same transaction (they were opened without MFA) and signs in again with password and MFA. (4) Platform admins are invited the same way: invitations with no organization (migration 0019, nullable organization_id with a check that it is NULL exactly for platform_admin), POST/GET/DELETE /admin/invitations for platform admins. (5) The first platform admin: `make bootstrap-admin EMAIL=...` (python -m medlens.cli.bootstrap_admin) creates a platform-admin invitation and e-mails it; refused while an active platform admin exists (checked under an advisory lock); a rerun replaces the open invitation; the token is printed only in local and test environments, and elsewhere a failed e-mail is an error (rerun after fixing the settings). Audited as invitation.created and platform.bootstrap_invitation_created.
  Why: owner's decisions (invitation-only staff, no seeded users, the admin signs in like everyone else); one link keeps onboarding to one step for people without an account, and ending passwordless sessions keeps a former consumer session from carrying staff permissions without MFA.
  Alternatives rejected: a seeded or environment-configured admin password (a known credential in every deployment); the bootstrap printing the token everywhere (it would land in deployment logs); invitations by phone (staff sign in by e-mail); accepting by token alone without proving the address (the e-mailed token is the proof for new accounts; existing accounts must also be signed in with that verified address).
  Revisit when: a frontend exists (set MEDLENS_APP__FRONTEND_URL), or operators need the bootstrap without e-mail in production (a one-time token written to a file readable only by the operator).
  Decided by: owner (invitation-only, bootstrap command, demo automation); details agent-proposed, awaiting owner review.

2026-11-19 Accounts: recovery codes and account administration (Phase 3 of 4)
  Decision: (1) Turning on MFA returns ten one-time recovery codes (10 characters from a 31-letter alphabet without look-alikes, about 49 bits each, shown as xxxxx-xxxxx), shown once and stored only as SHA-256 digests (mfa_recovery_codes, migration 0020). POST /auth/mfa/verify takes recovery_code instead of code (exactly one; case, spaces and hyphens ignored); each code works once and counts against the same five attempts per sign-in; the audit entry records the method and the codes left. GET /auth/mfa/recovery-codes counts the unused codes; POST replaces them all, from a session verified with MFA plus a current authenticator code. (2) Platform admins manage accounts under /admin/users, from a person's session verified with MFA (never an API key): list and search (part of an address or name, or a whole Nigerian phone number matched through its blind index; filters by status, global role and organization; phone numbers masked; erased accounts hidden), read one, and suspend, reactivate, sign out everywhere and reset MFA. Each action needs a reason (plain text, 3-500 characters) and is audited as user.admin_<action> with the admin as actor. Suspending ends every session and bumps perm_ver; resetting MFA removes the authenticator and the recovery codes and ends every session, so staff enrol again at their next sign-in. Admins cannot act on their own account (409), and the last active platform admin cannot be suspended (checked under an advisory lock, so two admins cannot suspend each other at once).
  Why: owner's decisions (MFA for all staff with recovery codes, so a lost phone does not lock anyone out; admins onboard and manage users instead of seeding them).
  Alternatives rejected: Argon2 for recovery codes (49-bit random codes need no slow hash; lookups stay one indexed query); recovery by e-mail code (an e-mail account takeover would then bypass MFA); suspending through role removal only (sessions and consumer accounts would keep working); a separate admin "step-up" re-authentication (every platform-admin session is already MFA-verified, as MFA is mandatory; revisit with long-lived sessions).
  Revisit when: support staff other than platform admins need account tools (a narrower permission), or regulators ask for second-person approval of MFA resets.
  Decided by: owner (recovery codes, admin-managed accounts); details agent-proposed, awaiting owner review.

2026-11-19 Accounts: no seeded users; the demo onboards like production (Phase 4 of 4)
  Decision: (1) The seed creates no users (its --staff-password, --staff-password-file and --reset-staff-logins options are removed); it still creates the organizations, products, batches and sample documents. (2) `make demo` onboards the way a deployment does: `make bootstrap-admin EMAIL=demo.admin@medlens.test` (the token is read from the local-only output), the admin creates its account from the invitation and sets up MFA, then invites demo.pharmacist (pharmacy_staff, MedLens Test Pharmacy), demo.manufacturer (manufacturer_staff, Emzor) and demo.regulator (regulator_admin, NAFDAC), each creating the account and setting up MFA; authenticator secrets, recovery codes, refresh tokens and the password stay in .demo/ (mode 600), and reruns refresh the saved sessions (the sign-in limit is unchanged). Consumers scan as guests with their own device ids: no SMS or e-mail code is sent. (3) `make demo-reset ACCOUNTS=1 CONFIRM=1` (local only, report first) also erases the demo's accounts (addresses @medlens.test and the "Seed ..." accounts of earlier seeds) the way an erasure does: personal data removed, memberships, sessions, recovery codes and open invitations ended, rows kept as deleted, audited as demo.accounts_erased, and the saved .demo/ sessions removed; then the bootstrap can run again. A database seeded before this change needs it once, since its seeded platform admin blocks the bootstrap. (4) The SMTP adapter never sends to reserved test domains (.test, .example, .invalid, .localhost; RFC 2606 and 6761): it refuses them without connecting, so demo and test invitations never reach the provider.
  Why: owner's decisions (no seeded users; admins onboard everyone; the demo stays one command and reuses saved sessions); mail to reserved domains can never arrive and would only cost the sending domain's reputation.
  Alternatives rejected: keeping seeded staff for the demo (a second, unrealistic way in, with a shared known password); consumers signing in by SMS in the demo (real messages through the configured SMS provider); the demo resetting accounts itself (owner: demo-reset is run by people only).
  Revisit when: a staging environment needs prepared accounts (script invitations against it, never seed users).
  Decided by: owner (no seeded users, demo automation, guest consumers); details agent-proposed, awaiting owner review.

2026-11-19 Accounts decisions confirmed; Greenbook snapshot import run by the owner
  Decision: (1) The owner restated the accounts decisions: staff join by invitation only and always belong to an organization with a set role; consumers sign themselves up (phone code, and since Phase 1 also an e-mail code, at the owner's request); organizations may register themselves but get no rights until a platform admin checks their licence (e.g. PCN), and the form is rate-limited; MFA for every staff account, with recovery codes; demo.sh does the bootstrap and invitations itself and reuses saved sessions. These are what Phases 1-4 implement (entries "Accounts: ..." of 2026-11-19); the owner's decisions in them are confirmed, and the details marked "agent-proposed, awaiting owner review" stay so until reviewed. (2) The full Greenbook snapshot (data/greenbook/greenbook-2026-11-18.csv.gz, 8,594 rows) is imported by the owner, report first (`make greenbook-import-snapshot GREENBOOK_SOURCE=data/greenbook/greenbook-2026-11-18.csv.gz`), then with CONFIRM=1; the agent does not apply it. (3) data/greenbook/ is listed in .gitignore on its own line (data/ already covered it), and tests/unit/test_repository_hygiene.py fails if the line is removed.
  Why: full snapshots carry no redistribution terms ("Greenbook data handling"), so they must never reach Git, even if the data/ rule is narrowed; importing 8,521 new and 73 changed registrations changes what scans are checked against, so a person reviews the report before applying it.
  Alternatives rejected: relying on the data/ rule alone (one edit away from committing the register); the agent applying the import (the owner reviews the report).
  Revisit when: NAFDAC publishes terms or an API, or snapshot refreshes are automated (they then need another review gate, as noted in "Register sources and command names").
  Decided by: owner.

2026-11-25 E-mail only: SMS removed
  Decision: MedLens sends no SMS. The phone sign-in endpoints (POST /auth/otp/request, /auth/otp/verify), the SMS port and adapters (console, Termii, Africa's Talking), the phone-code store and the settings MEDLENS_SMS__* and MEDLENS_AUTH__OTP_TTL_SECONDS are removed. Every code is e-mailed: consumer sign-in (POST /auth/email-otp/request and /verify, the account created on first sign-in), address verification, password reset, adding an address, and invitations; guests can still scan with a device id and no account. MEDLENS_AUTH__OTP_MAX_ATTEMPTS now limits wrong attempts per e-mailed code (renamed MEDLENS_AUTH__EMAIL_CODE_MAX_ATTEMPTS on 2026-12-08). Phone numbers already stored on accounts stay (encrypted, with their blind index) and platform admins can still find accounts by them; no migration drops the columns. The sender domain is configuration only (MEDLENS_EMAIL__FROM_ADDRESS): no domain of the owner's appears in code, and the OpenAPI examples use example domains. Overrides §1 ("The only outbound SMS allowed is the OTP for login"), the SMS parts of the §2 Auth row and §4 ("Phone is the consumer identity"), and the consumer parts of "Accounts: consumers sign themselves up, staff are invited" (2026-11-19).
  Why: owner's decision (cost): e-mail is free at this stage and already carries every staff message; one channel is one provider to operate and secure.
  Alternatives rejected: keeping SMS behind a disabled setting (dead code and settings to maintain and secure); dropping the phone columns (a migration that destroys data for no gain; existing numbers stay useful to admins).
  Revisit when: users without e-mail must sign in (phone-only consumers are common in Nigeria: add a provider back behind a port), or a cheaper channel such as WhatsApp is approved.
  Decided by: owner.

2026-11-25 Second-person approval of reference images
  Decision: the person who uploaded a reference image cannot approve it: ReferenceImageService.review refuses (403, audited as reference_image.self_approval_refused, the image stays pending) whenever the reviewer is the uploader and the decision is approve; any other holder of product:review may approve it. The uploader may still reject their own image (a withdrawal trusts nothing new). Approvals record the uploader in the audit entry, and own_upload when the flag below allowed it. The image keeps uploaded_by, verified_by (the reviewer), created_at and reviewed_at, as before (no migration). MEDLENS_VERIFICATION__REFERENCE_IMAGE_SELF_APPROVAL (default false) lets the uploader approve, for local and test only: staging and production refuse to start with it on. Enforced in the service, not only in a client; the API contract is unchanged apart from the new 403 case.
  Why: owner's decision; an approved reference image changes what every scan of the product is compared with, so it needs two people (CLAUDE.md §5: humans approve consequential actions).
  Alternatives rejected: a database constraint (the local flag must be able to lift the rule); blocking rejections by the uploader too (withdrawing an image is harmless); a second approval on top of the reviewer's (one independent reviewer meets the rule at today's volume).
  Revisit when: manufacturer-supplied references arrive through product claims (the same rule applies to them; reviewers may also need to be from another organization than the uploader), or volume makes two-person review a bottleneck.
  Decided by: owner.

2026-11-25 Visual check: pack cropping, scoring off until calibrated, calibration harness (steps 1-2 of the owner's visual-check plan)
  Decision: (1) Before embedding, scan photos and reference images both pass through the same crop (verification/pack_crop.py, OpenCV in the worker): edges on a downscaled grey copy, closed into blobs, the largest blob's box taken as the pack when it covers 10-97% of the frame with sides no more than 6:1, plus a 3% margin, cut from the full-resolution photo. No pack detected (undecodable, no boundary, too small, implausible shape): the full photo is used and flagged (pack_detected false, no_pack_reason; logged as visual.no_pack_detected and reference_image.no_pack_detected). Cropped vectors carry the embedding version <model>+packcrop-v1, so they are never compared with full-photo vectors and the hourly backfill re-embeds existing references. MEDLENS_VERIFICATION__PACK_CROP (default on) switches it. (2) The visual signal changes no verdict until the owner approves calibrated thresholds: MEDLENS_VERIFICATION__VISUAL_CHECK_SCORING (default off); off, the similarity, cropping outcome and model version are recorded with every scan (scans.signals.visual_check, counted false) and visual_mismatch stays unavailable as when no references exist; on, it is scored at weight 0.35 and the scorer version gains "+visual". The production thresholds (0.85 match, 0.60 mismatch) are unchanged. (3) scripts/eval.py --visual DIR (make visual-calibration DIR=..., in the worker image for the production model) scores the owner's labelled photos (DIR/genuine, fake, proxy; optional reference/, or per-product folders; without reference/, genuine photos are compared leave-one-out) with the same crop, and writes DIR/visual-calibration-report.md and .json: per-class min, median, max and histogram; false accepts (fake or proxy at or above match) and false rejects (genuine below match; genuine at or below mismatch) at 0.85 / 0.60; a sweep from 0.40 to 0.99; recommended thresholds favouring false rejects (match: the lowest accepting no fake or proxy photo; mismatch: the highest below it giving at most 5% of genuine photos the full penalty); a warning under 30 photos per class. It fails with a clear message (exit 2) when the folder is missing or a class is empty. Tested on placeholder shapes and stand-in vectors only; no pack photos were collected, downloaded or generated.
  Why: owner's plan: background and hands add noise to the embedding; thresholds chosen before any real photo was measured must not decide verdicts; the owner reviews a report on their own photos first.
  Alternatives rejected: a learned pack detector (a new model and dependency before measuring the simple one); scoring the visual check meanwhile (uncalibrated thresholds would flag genuine packs); comparing new cropped vectors with old full-photo vectors (meaningless similarities).
  Revisit when: the owner has reviewed a calibration report on real photos (set the thresholds, then decide on VISUAL_CHECK_SCORING), or many real photos come back pack_detected false (improve or replace the detector).
  Decided by: owner (the plan and its constraints); detector, report and recommendation rules agent-proposed, awaiting owner review.

2026-11-30 Visual thresholds: minimum gap, partial zone, lookalikes, quality gate
  Decision: (1) The visual thresholds are settings, MEDLENS_VERIFICATION__VISUAL_MATCH_THRESHOLD (0.85) and VISUAL_MISMATCH_THRESHOLD (0.60), both PROVISIONAL until calibrated on real photos; the match threshold must exceed the mismatch threshold by at least 0.05 (core.config VISUAL_MIN_GAP), or settings refuse to load. (2) Between them the visual signal is a partial penalty that scales linearly with the similarity, and the scan's confidence is multiplied by 0.85 (scoring.VISUAL_UNCERTAIN_CONFIDENCE, provisional too); it applies only while VISUAL_CHECK_SCORING is on. (3) The calibration report's recommendation keeps the 0.05 gap and lets at most 2% of genuine photos take the full penalty (owner's bound 1-2%; 2% chosen because the policy favours false rejects, and with fewer than 50 genuine photos 1% would allow none); every threshold in the report is marked provisional. (4) proxy/ photos are reported separately as "wrong-product lookalikes (not real counterfeits)": excluded from the counterfeit false-accept rate and never used to set thresholds, which come from genuine and fake photos only; fake/ should hold lab-confirmed counterfeits from review cases when they exist. (5) Unclear photos stay with the quality gate: a scan that fails it is INCONCLUSIVE and the visual check never runs (tested); the harness applies the same gate (pipeline.quality_reasons, production thresholds) and leaves such photos out of the statistics, listed as retakes.
  Why: owner's decisions: a gap keeps an uncertain zone instead of a cliff; lookalikes of other products are not the counterfeits the check must catch; a blurry photo's low similarity is a photo problem, not evidence.
  Alternatives rejected: the earlier recommendation rule without a gap (it could put the mismatch threshold 0.01 under the match threshold); counting lookalikes as counterfeits (they would set thresholds from the wrong problem).
  Revisit when: the calibration on real photos is reviewed (set both thresholds and the 0.85 confidence factor, then drop "provisional").
  Decided by: owner; the 2% bound and the 0.85 confidence factor agent-proposed, awaiting owner review.

2026-11-30 Manufacturer-supplied reference images through product claims (design, proposed, not built)
  Proposal: reference images come from the registration holder (linked by an approved product claim) or an organisation it authorised, as today; platform-admin uploads stay for testing only. Each image needs approval by a reviewer other than the uploader (built), from another organisation than the uploader's. A product's visual matching switches on only once it has a minimum approved set per pack design (proposed: 3 front and 2 back photos; blister optional). Uploads pass the scan quality gate and pack detection in the worker before review (failures go back as needs_retake with the reason); metadata is already stripped by re-encoding; near-duplicates (perceptual hash) of existing references are refused. Provenance and versioning: a pack_designs table (product, label, active from, retired at, the claim and evidence it came from); each reference image belongs to one design; scans are compared with every active design's set and record which design and version matched. Withdrawal: POST /reference-images/{id}/withdraw (holder, reviewer or platform admin, reason required, audited) takes effect immediately (excluded from matching, cache cleared); a set falling below the minimum switches that design's matching off. Existing API contracts stay; all of it is additive.
  Open questions: the minimum set per side; whether scans already compared with a withdrawn image are re-scored or only flagged for regulators; how long a retired design stays matchable after a redesign (old stock stays on shelves); whether manufacturers may see why an image was rejected beyond the quality reason; whether reviewers must be regulators only, or platform admins too.
  Revisit when: the owner answers the open questions; then build it as its own phase.
  Decided by: agent-proposed (owner's requirements of 2026-11-30), awaiting owner review.

2026-11-30 Manufacturer reference images through product claims (built; supersedes the proposal of the same day)
  Decision: (1) Pack designs (pack_designs, migration 0021): POST/GET /products/{nafdac}/pack-designs, declared by the registration holder or an organisation it authorised (audited as pack_design.declared). A redesign names the design it replaces and when the switch happened: switch_date (first manufacture date in the new design) or last_old_batch (a declared batch with its manufacture date); the old design then matches batches made up to the switch, the new one those made after; with neither, the old design stays matchable for MEDLENS_VERIFICATION__PACK_DESIGN_GRACE_MONTHS (36) and the design/batch signal stays unavailable (both windows unknown). A design can be replaced once. Uploads take an optional pack_design_id (default: the latest design; an "Original design" is created when there is none; existing images were moved to one per product). (2) Minimum set per design before visual matching uses it (pack_designs.visual_ready, re-evaluated on every approval and withdrawal and hourly for configuration changes): MEDLENS_VERIFICATION__REFERENCE_MIN_FRONT 3, _MIN_BACK 2, and _MIN_INNER 1 inner-pack photo (blister, bottle or sachet: new pack sides, with side panels) for designs sold loose (sold_loose, default true); side panels recommended where they carry the NAFDAC number or batch. Varied angles and lighting: the worker sends back a photo within MEDLENS_VERIFICATION__REFERENCE_DISTINCT_BITS (6) of another of the same design and side (near_duplicate); it cannot verify lighting beyond that. (3) The automatic check runs in the worker before any review: the scan quality gate, pack detection (no_pack_detected) and near-duplicates; a failure makes the image needs_retake with its reasons (status values: pending, needs_retake, approved, rejected, withdrawn); a review before the check answers 409. Metadata is stripped by the upload's re-encoding, as before. (4) Reviewers: regulators (a regulator organisation's product:review holders) approve or reject; platform admins never do (403); nobody approves an image they uploaded (the second-person rule, liftable only by the local/test flag) or one from their own organisation; manufacturers never approve. (5) Withdrawal: POST /reference-images/{id}/withdraw with a reason, immediate (excluded from matching, readiness re-evaluated), audited with its kind: holder (the registration holder or an authorised organisation), reviewer (a regulator), or a platform admin's urgent_technical or urgent_mistake (urgency required, otherwise 422). (6) Withdrawing an approved image re-scores in shadow (outbox event reference_image.withdrawn, worker task medlens.reference_images.rescore): the scans of the product made while it was approved whose visual check used it (scans now record reference_image_id and pack_design_id; older scans compared with the product's references at all), at most 1000 per withdrawal (more are logged); the pipeline reruns without the vision model and saves nothing; shadow_rescores rows show "was X, would now be Y" at GET /reference-images/{id}/rescores (regulators and platform admins; LIKELY_GENUINE that would now be flagged first, then other changes, then unchanged; cursor pagination with a ranked cursor). Verdicts change only through review (the case flow, audited). (7) Visual matching compares a scan with the designs its manufacture date allows (the declared batch's, else the date read on the pack; unknown: every matchable design) and records the closest image and design. A pack that clearly resembles another design (similarity at or above the match threshold) while its batch belongs to a design it does not resemble is the signal design_batch_mismatch.
  Proposed for owner review: design_batch_mismatch weight 0.25 (scoring.VISUAL_WEIGHTS): alone below the suspicious threshold (0.3), because a holder's declared switch date can be wrong, enough with one other finding; scored only with MEDLENS_VERIFICATION__VISUAL_CHECK_SCORING (off), recorded with every scan meanwhile (signals.visual_check.design_batch_mismatch); reason shown as VISUAL_MISMATCH.
  Why: owner's answers of 2026-11-30 to the proposal's open questions (the minimum set, shadow re-scores instead of silent re-scoring, designs tied to batches with a 36-month default, regulators as the only reviewers).
  Alternatives rejected: silent re-scoring after a withdrawal (verdicts would change without review); re-running the vision model in shadow (cost on every affected scan); matching every design for every pack (a redesign would let an old-design counterfeit of a new batch pass); verifying lighting variety automatically (no reliable cheap measure; near-duplicates are refused instead).
  Revisit when: the owner reviews the 0.25 weight; real reference sets show the minimum is too strict or too loose; withdrawals affect more than 1000 scans.
  Decided by: owner (the requirements); the weight, the near-duplicate distance and the 1000-scan cap agent-proposed, awaiting owner review.

2026-12-02 Owner review: visual-check values approved; re-scores reach every scan
  Decision: (1) design_batch_mismatch weight 0.25 approved; it counts only with MEDLENS_VERIFICATION__VISUAL_CHECK_SCORING on. (2) The 6-bit near-duplicate distance (MEDLENS_VERIFICATION__REFERENCE_DISTINCT_BITS) approved. (3) Shadow re-scores run in batches of at most 1000 scans (workers/reference_images.py MAX_RESCORES): each batch takes the scans not yet re-scored for the withdrawn image, LIKELY_GENUINE first, then oldest first; when more remain, the batch emits the same outbox event (reference_image.withdrawn) in its own transaction, so the next batch runs until every affected scan has a row. Failed scans keep their failed row, listed for regulators, and are not retried. (4) The 2% genuine full-penalty bound and the 0.85 confidence factor approved as provisional; visual scoring stays off until the owner reviews a calibration report on real photos. Amends "Manufacturer reference images through product claims (built)" (the cap no longer only logs) and "Visual thresholds: minimum gap, partial zone, lookalikes, quality gate".
  Why: owner's review of 2026-12-02: every affected scan must reach regulators, the riskiest verdicts first.
  Alternatives rejected: logging scans over the cap (they would never reach regulators); one unbounded batch (one task holding a transaction over thousands of pipeline runs); re-queuing with Celery directly (lost if the worker dies before sending; the outbox is durable).
  Revisit when: real photos are calibrated (the thresholds and visual scoring), or withdrawals regularly affect so many scans that batches back up the ml.embed queue.
  Decided by: owner.

2026-12-07 API metrics on their own port; route authentication checked (accepted with conditions 2026-12-07)
  Decision: (1) The API serves Prometheus metrics on its own port, MEDLENS_OBSERVABILITY__API_METRICS_PORT (default 9101, 0: off), from a server started and stopped with the app's lifespan (core/metrics.py), like the workers' port 9100; the app port 8000 serves no /metrics (404). Both metrics servers listen on MEDLENS_OBSERVABILITY__METRICS_HOST: 127.0.0.1 by default; the container images set 0.0.0.0 so Prometheus reaches them on the container network; on a host without containers it must be the private interface's address. A port in use stops the API at startup. Prometheus scrapes api:9101; docker compose publishes it on 127.0.0.1 only (API_METRICS_HOST_PORT) for local load tests, and publishes no worker metrics port (tests/unit/test_exposure.py: every compose port is on loopback). Replaces the consequence "/metrics is served on the API port and must not be routed publicly" of "Token revocation while Redis is down". (2) tests/unit/test_route_auth.py walks every API route's dependencies and fails unless the route requires authentication (get_current_principal or the MFA enrolment token) or is listed, with its reason, as public (16 routes) or open to guests (POST /scans, GET /scans/{id}); and fails unless every route a stranger can call declares a rate limit or is listed, with its reason, as not needing one (see "Limits on public routes"). The lists must match exactly.
  Owner's conditions and how each was checked (2026-12-07): (a) No other way in. In the repository: compose publishes ports on loopback only (tested), and the metrics servers listen on loopback unless told otherwise (tested; measured with Uvicorn: 127.0.0.1:9177 refused from the machine's LAN address, 0.0.0.0:9177 reachable from it). Outside the repository (firewalls, security groups, load balancers, Kubernetes Services): there are no deployment manifests yet, so each deployment must pass `make exposure-check PUBLIC_URL=... [HOST=...]` (scripts/check_exposure.py), run from outside its network: /metrics through the public URL answers 404 and ports 9100 and 9101 refuse connections on every address the host resolves to; it warns when /health/ready is public. (b) Prometheus can reach it: compose scrapes api:9101 (tested in test_alert_rules). Platforms that expose one port per service (managed "web service" platforms) cannot scrape a second port: there, metrics need another path (OTLP push through the collector, or a scrape token on the app port); not built, decided when a platform is chosen. (c) Port 8000 is clean: /metrics on the app port answers 404 (tested, and measured with Uvicorn). (d) Several processes: one Uvicorn process per container ("No Gunicorn"); measured with `--workers 2`: the second process cannot bind the metrics port and Uvicorn stops the whole server, so several processes never run with partial metrics (documented in core/metrics.py).
  Why: owner's request (2026-12-07 review): /metrics on the routed port relied on load-balancer configuration alone, and nothing stopped a new route from shipping without authentication or a rate limit.
  Alternatives rejected: a scrape token on the app port (a new secret to generate, distribute to Prometheus and rotate; kept as the fallback for one-port platforms); an authentication middleware with a path allowlist (it would duplicate the per-route dependencies, which also carry RBAC and the guest and MFA variants, and could drift from them); metrics servers listening on every interface by default (measured: reachable from the LAN unless a firewall stops it).
  Revisit when: a hosting platform is chosen (condition b), or metrics must cross a network boundary (add TLS or a scrape token to the metrics port), or a route needs a new kind of authentication (add its dependency to REQUIRED in the test).
  Decided by: owner (the separate port, accepted on conditions a-d); the listen-address default, the exposure check and the test's design agent-proposed, awaiting owner review. Each deployment's exposure check is for the owner to run and approve.

2026-12-07 Limits on public routes (awaiting owner review, route by route)
  Decision: every route a stranger can call was asked "what happens if a stranger calls this 10,000 times?"; the answers, and the limit each one got:
  - POST /auth/login: 10,000 password guesses. Per-IP limit (5/min, fails closed) and the progressive per-account lockout (unknown accounts counted alike). Unchanged.
  - POST /auth/email-otp/request, /auth/password/forgot, /organizations/register, and (signed in) /users/me/email: 10,000 e-mails to one victim's inbox; the per-IP limit alone allowed one IP 7,200 a day. New: per address, whoever asks and from wherever, one code a minute (MEDLENS_RATELIMIT__EMAIL_CODE_COOLDOWN_SECONDS, 60) and five an hour (EMAIL_CODES_PER_HOUR), shared by all four flows, checked before the address is looked up so the 429 is the same for addresses with and without an account (tested), failing closed without Redis (ratelimit/addresses.py). Registration checks it before anything is written (tested: one organization for two attempts).
  - POST /auth/email-otp/verify, /auth/password/reset, /organizations/register/verify: 10,000 code guesses. Five tries per code, then the code is dead; per-IP limit. Unchanged.
  - POST /auth/mfa/verify: needs the login's mfa_token (a password first); five tries per sign-in; per-IP limit. Unchanged.
  - GET /invitations/{token}, POST /invitations/{token}/accept-new: need an unguessable token; per-IP limit. Unchanged.
  - POST /auth/refresh: unguessable 256-bit tokens, but each call was a database lookup with no limit. New: per client IP, MEDLENS_RATELIMIT__REFRESH_PER_MINUTE (60, fails open).
  - GET /products, GET /products/{nafdac}: unlimited trigram searches and a full copy of the register. New: per client IP, PUBLIC_READS_PER_MINUTE (120, fails open). The register is public data; the limit bounds load and scraping speed, it does not hide anything.
  - POST /scans (guests): OCR and possibly a model call each. Per-IP limit (10/min), the daily model budget and queue backpressure (503 above 2000 queued). Unchanged.
  - GET /scans/{id}: polling, a database read each, no limit; scan ids are UUIDv7 (74 random bits) and guests also need the scan's device id. New: SCAN_READS_PER_MINUTE (120, per client IP for guests, per user or key signed in; fails open). Polling once a second stays within it.
  - GET /health/ready: three dependency probes per call, 30,000 for 10,000 calls. Not rate-limited (a 429 would make the orchestrator drop a healthy instance); instead one shared report reused for MEDLENS_APP__READINESS_CACHE_SECONDS (1 s), concurrent calls waiting for one probe run (tested: 50 calls, one run). It should not be routed publicly (the exposure check warns).
  - GET /health/live, GET /.well-known/jwks.json: constant or in-memory answers, no I/O; not rate-limited (a 429 on liveness would make the orchestrator restart a healthy instance).
  tests/unit/test_route_auth.py fails if a public or guest route has no rate limit and is not listed in NOT_RATE_LIMITED with its reason.
  Not solved by rate limits (open, for the owner): (1) Per-IP limits and Nigerian mobile networks: carriers put many subscribers behind one address (carrier-grade NAT), so 5 sign-ins or 10 guest scans a minute per IP can refuse real users at scale. Measure 429s per bucket (medlens_ratelimit_rejections_total) in the pilot before raising limits or keying them differently. (2) Registration still creates an organization, an account and a membership per new address before verification: many addresses over many IPs leave junk pending rows. Options: purge unverified registrations after a few days (a maintenance task), or hold the registration in Redis until the address is verified; and/or a CAPTCHA (a new dependency and vendor). (3) No global cap on outbound e-mail: many addresses over many IPs still cost sending quota and domain reputation; a global hourly cap would protect them but let an attacker block sign-in codes for everyone. (4) Rate limits do not stop a distributed flood; that needs protection at the edge (CDN or WAF) in front of the load balancer.
  Why: owner's review (2026-12-07): no route approved as a batch.
  Alternatives rejected: rate-limiting the health probes (orchestrators would drop or restart healthy instances); per-address limits keyed by flow (an attacker would rotate flows: four flows, four times the e-mails); answering a limited address with the same 202 and sending nothing (the owner of the address could not tell why no code arrived).
  Revisit when: pilot metrics show 429s for real users (CGNAT), or the open items above are decided.
  Decided by: agent-proposed, awaiting owner review route by route.
