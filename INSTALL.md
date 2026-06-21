# Installing QueryForge

Two install paths:

- **Non-prod (offline)** — runs the demo with no API key, no model download, no DB server. Uses the rule-based `heuristic` generator. This is all you need to explore the project.
- **Prod** — adds real LLM providers (Anthropic / OpenAI / Gemini), semantic embeddings, and a persistent vector store.

Both share the same base setup below. Do the base setup once, then pick a path.

---

## 0. One-time: avoid the conda trap (macOS/Linux)

If you use Miniconda/Anaconda, its `base` environment auto-activates in every new shell and puts conda's Python and its `pip` / `pytest` / `streamlit` scripts ahead of your project's venv on `PATH`. That is what causes the confusing "wrong Python" errors (e.g. a 3.12 project somehow running under conda's 3.9). Turn auto-activation off once:

```bash
conda config --set auto_activate_base false
```

Then **open a new terminal** before continuing. Two habits prevent the rest:

1. Create the venv from an explicit interpreter (Step 2).
2. Run tools as modules — `python -m pip`, `python -m pytest`, `python -m streamlit` — never the bare command. `python -m` always uses the *currently active* interpreter, so it can't silently drift back to conda.

---

## 1. Prerequisite: Python 3.10+

QueryForge requires Python **3.10 or newer** (it uses 3.10+ type-union syntax that pydantic evaluates at runtime; 3.9 will fail to import). Check what you have:

```bash
python3.12 --version    # or python3.11 / python3.10
```

Use whichever 3.10+ command exists on your machine in the steps below (examples use `python3.12`).

---

## 2. Base setup (do this once, for either path)

```bash
unzip queryforge.zip
cd queryforge

# Create an ISOLATED venv from the 3.10+ interpreter.
# Do NOT use --system-site-packages — inheriting global packages (e.g. an old
# spaCy that pins pydantic v1) is what causes dependency-conflict errors.
python3.12 -m venv .venv

# Activate it
source .venv/bin/activate

# CONFIRM you are on the right interpreter BEFORE installing anything.
# This must print 3.10+ and a path inside .venv — if it shows 3.9 or a
# miniconda path, the venv was built by the wrong interpreter: deactivate,
# `rm -rf .venv`, and recreate with the full path to your 3.12 binary.
python -c "import sys; print(sys.version); print(sys.executable)"

# Make sure pip exists inside the venv, then upgrade it.
python -m ensurepip --upgrade
python -m pip install --upgrade pip
```

If `python -m ensurepip` reports it's missing, recreate the venv with pip seeded automatically: `python3.12 -m venv --upgrade-deps .venv`.

---

## 3a. Non-prod (offline) install

```bash
python -m pip install -r requirements.txt
python -m pip install -e .          # registers the `queryforge` package from src/

python scripts/seed.py              # build the demo SQLite databases
python -m pytest -q                 # expect: 20 passed
python eval/benchmark.py            # expect: 100% execution accuracy
```

Run it (offline, heuristic generator — no key needed):

```bash
python -m streamlit run app/streamlit_app.py
# or the API:
python -m uvicorn queryforge.api:app --reload --app-dir src
```

In the UI, leave the provider on **heuristic**. It answers simple questions (counts, list-all, top-N, single filters) fully offline. Complex joins need a real LLM — that's the prod path.

---

## 3b. Prod install (real LLM providers)

Do the base setup (Step 2) and the non-prod install (Step 3a) first, then add the production dependencies:

```bash
python -m pip install -r requirements-prod.txt
```

Create your environment file from the template and edit it:

```bash
cp .env.example .env
```

Set the provider block in `.env` for the provider you want. **You must set `QF_LLM_MODEL`** — its default is a Claude name, so it won't work for OpenAI/Gemini unless overridden.

**Anthropic (Claude):**
```
QF_LLM_PROVIDER=anthropic
QF_LLM_MODEL=claude-opus-4-8
ANTHROPIC_API_KEY=sk-ant-...
```

**OpenAI:**
```
QF_LLM_PROVIDER=openai
QF_LLM_MODEL=gpt-4o
OPENAI_API_KEY=sk-...
```

**Gemini** (uses Google's OpenAI-compatible endpoint; key from Google AI Studio):
```
QF_LLM_PROVIDER=gemini
QF_LLM_MODEL=gemini-2.5-flash
GEMINI_API_KEY=...
QF_LLM_MAX_TOKENS=4096
```

**Groq** (uses Groq's OpenAI-compatible endpoint; key from console.groq.com — very fast inference):
```
QF_LLM_PROVIDER=groq
QF_LLM_MODEL=llama-3.3-70b-versatile
GROQ_API_KEY=gsk_...
```

Optional, for full production behavior (semantic retrieval + persistent index):
```
QF_EMBEDDER=sbert
QF_VECTOR_STORE=chroma
```

If the app doesn't pick up `.env` automatically, export the same variables in the shell before launching (env vars are per-shell; a new terminal needs them again):

```bash
export QF_LLM_PROVIDER=gemini QF_LLM_MODEL=gemini-2.5-flash GEMINI_API_KEY=... QF_LLM_MAX_TOKENS=4096
python -m streamlit run app/streamlit_app.py
```

You can also switch provider/model live in the Streamlit sidebar — but the matching package must be installed (done by `requirements-prod.txt`) and the API key must be in the environment.

---

## Troubleshooting (every error this guide prevents)

| Symptom | Cause | Fix |
|---|---|---|
| `Package 'queryforge' requires a different Python: 3.9.x not in '>=3.10'` | venv built by Python 3.9 | Recreate venv from a 3.10+ interpreter (Step 2) |
| `No module named pip` | venv created without pip seeded | `python -m ensurepip --upgrade`, or recreate with `--upgrade-deps` |
| `spacy ... requires pydantic <1.9 but you have 2.x` | venv inherited global packages | Recreate venv **without** `--system-site-packages`; keep unrelated tools in separate venvs |
| `pydantic-core 2.x.x is incompatible with pydantic ...` | running under conda's broken base, not the venv | `python -c "import sys; print(sys.executable)"` — if it's miniconda, fix conda auto-activation (Step 0) and use `python -m` |
| `pytest` / `streamlit` import from a `miniconda3/...` path | bare command resolved to conda's script | Run as a module: `python -m pytest`, `python -m streamlit run ...` |
| Gemini missing from the UI dropdown | older app file | Use this bundle (dropdown already includes `gemini`) |
| `Bad JSON from model` / "model output looks truncated" | response hit the token cap (thinking models eat budget) | Raise `QF_LLM_MAX_TOKENS` (e.g. 8192) or use a lighter model like `gemini-2.5-flash-lite` |

**Golden rule:** after activating the venv, run `python -c "import sys; print(sys.executable)"` once and confirm the path is inside `.venv`. If it is, and you always use `python -m ...`, none of the above can happen.
