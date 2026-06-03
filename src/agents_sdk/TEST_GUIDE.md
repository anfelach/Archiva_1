# Testing the Diabetes Agent with Symptom Handling

## Overview
The diabetes agent now supports:
- ✅ Physical symptoms (frequent urination, excessive thirst, weight loss, etc.)
- ✅ Lab values (HbA1c, fasting glucose, OGTT)
- ✅ Recommendations without diagnosis
- ✅ Combined symptom + lab analysis

## Quick Start

### 1. Run All Tests
```powershell
python -m src.agents_sdk.run
```
This runs 10 comprehensive tests including the new symptom-based scenarios.

### 2. Run Diabetes-Specific Tests
```powershell
# Run all diabetes scenarios
python -m src.agents_sdk.test_diabetes_symptoms all

# Interactive mode (ask questions one by one)
python -m src.agents_sdk.test_diabetes_symptoms interactive

# Test a single query
python -m src.agents_sdk.test_diabetes_symptoms "I have frequent urination and excessive thirst"
```

## Test Scenarios

### New Symptom-Based Tests:

1. **Physical Symptoms Only**
   - "I've been experiencing frequent urination, excessive thirst, and unexplained weight loss"
   - Tests symptom extraction without any lab values

2. **Labs + Symptoms Combined**
   - "My HbA1c is 7.1% and I've been feeling very fatigued with blurred vision lately"
   - Tests integration of both types of data

3. **Neuropathy Symptoms**
   - "I have tingling and numbness in my hands and feet, and my wounds are healing very slowly"
   - Tests recognition of neurological symptoms

4. **Insufficient Data**
   - "I feel tired sometimes. Could it be diabetes?"
   - Tests follow-up question generation

5. **Normal Labs**
   - "My fasting glucose is 95 mg/dL but I've been drinking more water than usual"
   - Tests reassurance recommendations

## Expected Output Structure

For diabetes queries, you should see:
```json
{
  "domain": "diabetes",
  "parsed_labs": {
    "hba1c_percent": 6.2,
    "fasting_glucose_mgdl": 112
  },
  "parsed_symptoms": [
    "frequent urination",
    "excessive thirst"
  ],
  "screening_category": "prediabetes_range",
  "reasons": [
    "HbA1c 6.2% is in the prediabetes range (5.7–6.4%).",
    "Fasting glucose 112 mg/dL is in the prediabetes range (100–125)."
  ],
  "recommendations": [
    "Consider consulting a healthcare provider for comprehensive evaluation",
    "Lifestyle modifications including balanced diet and regular exercise may benefit",
    "Monitor blood glucose levels regularly"
  ],
  "questions_to_confirm": [],
  "evidence": [...]
}
```

## Key Features to Verify

### ✅ Symptom Recognition
The agent should detect these diabetes symptoms:
- Frequent urination (polyuria)
- Excessive thirst (polydipsia)
- Unexplained weight loss
- Fatigue
- Blurred vision
- Slow healing wounds
- Tingling/numbness in extremities
- Increased hunger
- Dry skin
- Frequent infections

### ✅ Recommendations (Not Diagnosis)
The agent should:
- ❌ Never say "you have diabetes"
- ✅ Use phrases like "may benefit from," "consider," "recommend"
- ✅ Suggest consulting healthcare providers
- ✅ Recommend lifestyle modifications
- ✅ Suggest follow-up testing

### ✅ Routing
The coordinator should route to diabetes agent when it sees:
- Lab keywords: HbA1c, glucose, OGTT, insulin
- Symptom keywords: polyuria, polydipsia, weight loss, blurred vision, etc.

## Troubleshooting

### If tests don't run:
```powershell
# Make sure you're in the project root
cd C:\Users\ranah\Desktop\capstone-ragbase

# Check Python environment
python --version

# Install dependencies if needed
pip install -r requirements.txt
```

### If you get import errors:
```powershell
# Set PYTHONPATH
$env:PYTHONPATH = "C:\Users\ranah\Desktop\capstone-ragbase"
```

## Example Test Session

```powershell
PS> python -m src.agents_sdk.test_diabetes_symptoms interactive

🩺 DIABETES AGENT INTERACTIVE TEST MODE
Enter your query (or 'quit' to exit):

💬 You: I'm always thirsty and urinating frequently

🤖 Agent:
{
  "domain": "diabetes",
  "parsed_symptoms": ["excessive thirst", "frequent urination"],
  "screening_category": "insufficient_data",
  "recommendations": [
    "Based on your symptoms, consider consulting a healthcare provider",
    "Request HbA1c and fasting glucose testing for proper evaluation"
  ],
  "questions_to_confirm": [
    "What is your HbA1c percentage?",
    "What is your fasting glucose level in mg/dL?"
  ]
}

💬 You: quit
Goodbye!
```
