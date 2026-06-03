# Source Code

## Structure

```
src/
├── case_generators/       # Scripts to generate case studies
├── indexing/             # Scripts to build FAISS indexes
├── agents/               # Multi-agent system
├── ask_rag.py            # Interactive RAG demo
└── main.py               # Main entry point
```

## Quick commands

```bash
# Build indexes (one-time)
python src/indexing/build_index.py --domain diabetes
python src/case_generators/generate_diabetes_cases.py
python src/indexing/build_case_index.py --domain diabetes --case-dir data/processed/diabetes_cases

# Run single domain query
python src/ask_rag.py --domain diabetes

# Run multi-agent system
python src/main.py
```

## What's what

- `case_generators/` - Generate synthetic cases from datasets
- `indexing/` - Build FAISS indexes (from PDFs or cases)
- `agents/` - Multi-agent coordination logic
- `ask_rag.py` - Simple single-domain RAG for testing
- `main.py` - Full multi-agent system
