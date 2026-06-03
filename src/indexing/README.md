# Indexing Scripts

Scripts to build FAISS indexes with Azure embeddings.

## Files

- `build_index.py` - Build indexes from clinical guideline PDFs
- `build_case_index.py` - Build indexes from case study text files

## Usage

### Build Guideline Indexes

```bash
# From project root
python src/indexing/build_index.py --domain diabetes
python src/indexing/build_index.py --domain hypertension
python src/indexing/build_index.py --domain cholesterol
```

**Output:** `index/{domain}/index.faiss` and `meta.jsonl`

### Build Case Study Indexes

```bash
python src/indexing/build_case_index.py --domain diabetes --case-dir data/processed/diabetes_cases
python src/indexing/build_case_index.py --domain hypertension --case-dir data/processed/hypertension_cases
python src/indexing/build_case_index.py --domain cholesterol --case-dir data/processed/cholesterol_cases
```

**Output:** `index/{domain}_cases/index.faiss` and `meta.jsonl`

## Requirements

- Azure OpenAI API credentials in `.env` file
- `AZURE_EMBEDDING_DEPLOYMENT` set to `text-embedding-3-large`

## Index Statistics

| Domain | Type | Chunks/Cases | Dimensions |
|--------|------|--------------|------------|
| Diabetes | Guidelines | 2,816 | 3,072 |
| Diabetes | Cases | 800 | 3,072 |
| Hypertension | Guidelines | 4,819 | 3,072 |
| Hypertension | Cases | 320 | 3,072 |
| Cholesterol | Guidelines | 5,057 | 3,072 |
| Cholesterol | Cases | 800 | 3,072 |
