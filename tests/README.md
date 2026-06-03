# Tests

## Evaluation Scripts

### evaluate_classification_accuracy.py

Tests each domain agent's ability to correctly classify clinical values against known diagnostic thresholds.

**Purpose:** Validates that agents correctly apply ADA 2024, ACC/AHA, and ESH guidelines for classification.

**Test Coverage:**
- Diabetes: 12 test cases (normal, prediabetes, diabetes ranges)
- Hypertension: 12 test cases (normal, elevated, stage 1, stage 2, hypertensive crisis)
- Cholesterol: 12 test cases (optimal, borderline high, high, very high)

**Usage:**
```bash
python tests/evaluate_classification_accuracy.py
```

**Output:**
- `classification_accuracy_results.csv` - Detailed results table
- `classification_accuracy_report.txt` - Full evaluation report
- Console summary with accuracy % per agent and overall

**Metrics:**
- Classification accuracy % per domain agent
- Overall classification accuracy %
- Pass/fail status for each test case
- Comparison of expected vs predicted categories

---

### evaluate_routing_accuracy.py

Tests the Gatekeeper + Coordinator's ability to correctly route queries to the appropriate domain.

**Purpose:** Validates that the pipeline correctly identifies query intent and routes to the right specialist agent.

**Test Coverage:**
- Diabetes queries: 5 test cases
- Hypertension queries: 5 test cases
- Cholesterol queries: 5 test cases
- Out-of-scope queries: 5 test cases
- Urgent/emergency queries: 3 test cases

**Usage:**
```bash
python tests/evaluate_routing_accuracy.py
```

**Output:**
- `routing_accuracy_results.csv` - Detailed results table
- `routing_accuracy_report.txt` - Full evaluation report with confusion matrix
- Console summary with accuracy % overall and per category

**Metrics:**
- Overall routing accuracy %
- Gatekeeper decision accuracy %
- Coordinator routing accuracy %
- Per-category accuracy breakdown
- Confusion matrix showing routing patterns

---

## Legacy Tests

### test_all_case_indexes.py

Tests all case indexes to verify they work correctly.

```bash
python tests/test_all_case_indexes.py
```

Expected output:
```
[SUCCESS] ALL CASE INDEXES WORKING CORRECTLY!
RESULTS: 3/3 tests passed
```

**Coverage:**
- Diabetes: 800 cases
- Hypertension: 320 cases  
- Cholesterol: 800 cases

**Validates:** index loading, Azure embeddings, FAISS search, result relevance.
