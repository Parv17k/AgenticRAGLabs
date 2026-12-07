# Homework: The Office Hours Bot

*A multi-agent course assistant with LangGraph and AgentShip, shipped under a budget.* The same handout as a PDF: [HOMEWORK.pdf](HOMEWORK.pdf).

**Builds on:** Agentic RAG (Modules 3–5) + Inference workshops · **Work:** individually · **Due:** ____________________

## The idea

Build the **Office Hours Bot** for a fictional course, *AGNT 6100*. A **supervisor** splits each
message into parts and sends each to a specialist, **in parallel**: *"Explain RRF, and when is the
midterm?"* gets both answers at once. Then make it **cheaper without making it worse**.

```
                       ┌─ Send(part) ─→ syllabus ─ agentic RAG subgraph you build:        ─┐
                       │                retrieve → grade⚡ → (rewrite⚡ → retrieve)* → answer │
Student ─→ route⚡ ─────┼─ Send(part) ─→ concepts ─ an AgentShip agent in pure YAML         ─┴→ merge → reply
  (split into parts,   │                (parts run in parallel)
   label each)         └─ escalate ───→ draft an email to the right TA → send_ta_email
                                        ⏸ PAUSES until a human approves
⚡ = the fast, cheap model (Step 7)
```

> **Disclaimer: AI-generated synthetic data.** The data in `data/`, including the course, people, email addresses, places, dates and
> policies in this homework were generated with AI for teaching. They are fictional, and any
> resemblance to real persons, courses or institutions is coincidental. Not affiliated with or
> endorsed by any university. Nothing is really emailed: "sending" appends a line to `outbox.jsonl`.

> **Budget: under $2 of API credit for the whole homework.** A full `python evaluate.py` costs about
> $0.05. It logs each run in `spend.json` and **refuses to start at $4**. Debug with `--only s1 m1`.

## Setup

Use the workshop repo, [AgenticRAGLabs](https://github.com/Parv17k/AgenticRAGLabs), with its virtual environment and `.env`. The starter
code is in `homework/office_hours/`. Every place you write code is marked `TODO (Step N)`, and
raises an error naming its step until you fill it in. Add `--env-file ../../.env` to every `agentship` command.

```bash
source .venv/bin/activate && docker compose up -d   # Postgres (checkpoints) + Phoenix (traces)
cd homework/office_hours && export PYTHONPATH=.
python kb.py "slip days"                            # BM25 search: works out of the box
```

## Steps

**1 · Explore.** Read `data/syllabus.md` and try `python kb.py "<query>"`. Find one query where
BM25 ranks the wrong section first. Save it for your report.

**2 · AgentShip warm-up (no Python).** Give `concepts.yaml` the `kb:search_concepts` tool and a prompt;
add the `concepts` member to `team.yaml`. Run `agentship run team.yaml -v --input "Explain embeddings"`
and watch `classify → route → dispatch`. It picks *one* specialist and can't retry: the real bot is a graph.

**3 · The syllabus subgraph** (`build_syllabus_graph` in `graph.py`; the diagram at the top of the
file is your spec). (3a) `grade`: keep only the passages that help answer the question. (3b)
`after_grade`: the conditional edge to `answer`, `rewrite` (if retries remain) or `give_up`. (3c)
`rewrite`: write a better query and **increment `retries`**, so the loop ends. (3d) Wire the edges.
Test: `python graph.py "Is there a lab section?"` must not invent one.

**4 · The supervisor, with parallel fan-out.** (4a) `route`: one model call that splits the message
into standalone parts (*"and the final report?"* → *"When is the final report due?"*), each with a
route, as JSON. (4b) `dispatch`: one LangGraph `Send` per part, so parts run in parallel; `merge`
(provided) joins the answers. (4c) `concepts`: build the agent from `concepts.yaml` with AgentShip's
`build_agent` and `await` its `run()`. Test:
`agentship run office_hours.yaml --input "Explain re-ranking, and when is the midterm?"` gives two answers.

**5 · Escalation with human approval.** (5a) In `draft_email`, return the drafted email as a
`send_ta_email` tool call on an `AIMessage`. (5b) Mark the tool `side_effecting=True` in `kb.py`,
and add `durability="checkpoint"` and `confirm_writes=True` to the spec in `build_agent()`. Then:

```bash
agentship serve --agents-dir .        # Studio: http://127.0.0.1:8000/studio
curl -s -X POST localhost:8000/v1/agents/office-hours:invoke \
  -H "Authorization: Bearer dev-secret" -H "Content-Type: application/json" \
  -d '{"input": "Please email the TA: I have the flu and need an extension on Homework 4."}'
curl -s -X POST localhost:8000/v1/agents/office-hours:resume \
  -H "Authorization: Bearer dev-secret" -H "Content-Type: application/json" \
  -d '{"session_id": "<from above>", "resume_value": {"approved": true}}'
```

The first call returns `"paused": true` with the draft; `outbox.jsonl` stays empty until you approve,
and rejecting writes nothing. Pause, **restart the server**, approve: it still works (Postgres).

**6 · Evaluate and improve accuracy.** Grow `golden.json` to **15+ questions**: 3+ per route, 3 that
need **two specialists** (route `"concepts+syllabus"`), 2 *ambiguous* ones ("extension for a job
interview?") and 1 the syllabus can't answer. Using `evaluate.py`, `results.json` and Phoenix
(localhost:6006), **fix two failures**; run each version twice, as outputs vary.

**7 · Ship it under budget.** `evaluate.py` also reports **$ per correct answer**, **p95 latency**, and
calls, tokens and $ **per node**: every loop is another model call.

- **7a · Baseline.** `FAST_MODEL=gemini/gemini-3.5-flash python evaluate.py --tag baseline` puts every
  node on the main model. Which node costs most, and why do routes differ?
- **7b · Cheap decisions.** In `make_models`, build the fast model (`FAST_MODEL`: Gemini 3.1 Flash-Lite,
  ~6× cheaper) for `route`, `grade` and `rewrite`; answers stay on the main model.
  **Target: ≥ 35% lower $ per correct answer, at most one more wrong answer.** Report p95 latency too.
- **7c · One more lever.** Predict, then measure one: fewer passages (`TOP_K`), a shorter router
  prompt, a cheaper model in `concepts.yaml`, or a `max_tokens` cap. Runs are logged in `runs.jsonl`.

**8 · Report.** `REPORT.md` (≤ 2 pages): before/after tables for Steps 6 and 7 with a paragraph each,
a Phoenix trace of a two-part question, your Step 1 BM25 miss and a fix, **what doesn't work yet**,
and the AI tools you used.

**Submit:**

- Your `homework/office_hours/` folder (with `golden.json`, `results.json`, `runs.jsonl`) and `REPORT.md`
- A ≤ 60-second recording: escalate → **paused** → approve → `outbox.jsonl` updated

## Grading (100 points + 10 bonus)

| Area | Points | Full marks when… |
|--------------------------|------:|-------------------------------------------------|
| Syllabus subgraph (3) | 20 | Grades, bounded rewrites, citations, admits what it can't find |
| Supervisor (2, 4) | 15 | Parts are standalone; two-specialist questions run in parallel |
| Human-in-the-loop (5) | 15 | Pauses; approve writes once; reject writes nothing; recording |
| Evaluation (6) | 20 | 15+ questions; two fixes with before/after numbers; repeated runs |
| Under budget (7) | 15 | Target met (or an honest analysis of why not); 7c measured |
| Report (8) | 15 | Clear, honest, trace screenshot, real limitations |

Staff will also run a **hidden question set**. Invented facts cost more than "I couldn't find that".
**Bonus:** *private escalations* (+4): emails hold health details, so draft them on a local model
(`ollama pull qwen2.5:3b`; `LOCAL_MODEL=ollama_chat/qwen2.5:3b`). Compare quality and latency, and say
what still leaves your laptop (who reads the message first?). Hybrid search with RRF that fixes your
Step 1 miss (+3). A prompt-injection attack planted in the syllabus, plus a defence (+3).

## Troubleshooting

| Problem | Fix |
|---|---|
| `tool 'kb:…' could not be imported` | Run `export PYTHONPATH=.` inside `homework/office_hours`. |
| `agentship serve` refuses a durable agent | Start Postgres with `docker compose up -d`, or for a quick test add `--allow-in-memory-durability` (runs won't survive a restart). |
| Port 8000 already in use | Add `--port 8077` and use that port in your `curl` commands. |
| `429` / rate-limit errors | The Gemini free tier allows 5 requests/minute. Enable billing, or evaluate with `--only`. |
| The bot answers "the passages don't mention…" when they do | Your grader dropped the passage. Print `state["passages"]` after `grade`. |
| An escalation sent an email without pausing | Check both halves of 5b: `side_effecting=True` *and* `confirm_writes=True`. |
| `InvalidUpdateError: ... can receive only one value per step` | Two parallel branches wrote the same state key. Specialists may only return `drafts` (it has a reducer that appends). |
| `evaluate.py` stops: "at your $4.00 budget" | That's the spending guard. Check `spend.json` and your provider's billing page before raising `HOMEWORK_BUDGET_USD`. |
| Bonus: `Connection refused` on port 11434 | Ollama isn't running: start it with `ollama serve`. |

## Questions or career guidance?

Have a question about this homework, or want career guidance? Schedule a call with us on Topmate:

- **Parv Khatri**: [topmate.io/parv39](https://topmate.io/parv39)
- **Harshul Jain**: [topmate.io/harshuljain13](https://topmate.io/harshuljain13)
