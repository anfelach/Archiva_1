# Case Study Generators

Scripts to generate synthetic clinical case narratives from CSV datasets.

## Files

- `generate_diabetes_cases.py` - Generate diabetes case studies from diabetes dataset
- `generate_hypertension_cases.py` - Generate hypertension case studies from hypertension dataset  
- `generate_cholesterol_cases.py` - Generate cholesterol case studies from cholesterol/CVD dataset

## Usage

```bash
# From project root

# Generate diabetes cases (800 cases)
python src/case_generators/generate_diabetes_cases.py

# Generate hypertension cases (320 cases)
python src/case_generators/generate_hypertension_cases.py

# Generate cholesterol cases (800 cases)
python src/case_generators/generate_cholesterol_cases.py
```

## Output

Each script produces:
- Individual `.txt` files with case narratives in `data/processed/{domain}_cases/`
- `case_metadata.json` with structured metadata for all cases

## Next Step

After generating cases, build the FAISS indexes:
```bash
python src/indexing/build_case_index.py --domain {domain} --case-dir data/processed/{domain}_cases
```
