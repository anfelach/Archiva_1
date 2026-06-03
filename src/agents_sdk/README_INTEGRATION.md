# Safet Integration Guide

## Overview

The **Safet Agent** is a deterministic safety filter built into the orchestrator that audits all chatbot responses before they reach users. It ensures medical responses follow safety guidelines by:

✅ **Removing diagnostic language** - No statements that diagnose or interpret labs for individuals  
✅ **Removing prescriptive language** - No directives about medications, doses, or treatment plans  
✅ **Neutralizing overconfident claims** - Downgrade guarantees to reflect uncertainty  
✅ **Adding emergency escalation** - Automatically detects red-flag symptoms and adds 911 guidance  
✅ **Enforcing educational boundaries** - All responses remain general and non-prescriptive

## Architecture

### Pipeline Flow with Safet (Built-in)

The pipeline has **three paths** based on gatekeeper decision:

**PATH 1: REDIRECT (out-of-scope queries)**
```
User Query → Gatekeeper (decision=REDIRECT)
    ↓
Quick rejection message
(Safet skipped - no medical content to filter)
```

**PATH 2: URGENT (emergency symptoms)**
```
User Query → Gatekeeper (decision=URGENT)
    ↓
Safet Agent (formats emergency message)
    ↓
Output Agent (user-friendly format)
```

**PATH 3: ALLOW (standard medical queries)**
```
User Query → Gatekeeper (decision=ALLOW)
    ↓
Coordinator (routing)
    ↓
Domain Agent (diabetes/hypertension/cholesterol)
    ↓
Safet Agent (safety filter)
    ↓
Output Agent (user-friendly format)
```

### Path Decision Logic

**REDIRECT** is triggered when:
- Query is completely off-topic (e.g., "What's the weather?")
- User asks about non-medical topics
- → Result: Quick rejection, no medical processing

**URGENT** is triggered when:
- Gatekeeper detects emergency keywords (chest pain, stroke symptoms, etc.)
- Life-threatening situation mentioned
- → Result: Immediate 911 guidance via safet, skips diagnosis

**ALLOW** is triggered when:
- Medical query within scope (diabetes, hypertension, cholesterol)
- Lab values provided or informational questions
- → Result: Full pipeline through domain expert

### Key Components

1. **safet_agent.py** - The safety filter agent
   - Input: `candidate_response` (string)
   - Output: `SafetAgentOut` (structured JSON with modifications tracked)

2. **output_agent.py** - User-friendly response formatter
   - Input: `SafetAgentOut` (JSON)
   - Output: `OutputAgentResponse` with formatted text for users

3. **orchestrator.py** - Unified orchestrator with built-in safet filtering
   - Calls gatekeeper → evaluates three paths (REDIRECT/URGENT/ALLOW)
   - For ALLOW: coordinator → domain agents → safet → output
   - For URGENT: safet → output (skips coordinator and domain agents)
   - For REDIRECT: skips all medical processing (no safet needed)
   - **Single source of truth** - no need for separate files

## Usage

### Running the Pipeline

```bash
# Main pipeline runner (safet enabled by default)
python src/agents_sdk/run_pipeline.py

# Standard test runner (safet enabled by default)
python src/agents_sdk/run.py

# Legacy safet-specific runner (still works)
python src/agents_sdk/run_safet.py
```

### Programmatic Usage

```python
from src.agents_sdk.agents import orchestrator_agent
from agents import Runner

# Safety filter is built-in - no configuration needed
result = await Runner.run(orchestrator_agent, input=query)
```

## Output Schema

All orchestrator responses follow this structure:

```json
{
  "developer_log": "GATEKEEPER: decision=ALLOW, topic_hint=diabetes COORDINATOR: route_to=diabetes DOMAIN AGENT (diabetes): screening_category=Prediabetes, recommendations_count=5 SAFET: escalation_required=False, modifications_count=2 OUTPUT: formatted_output ready",
  
  "user_response": "Based on the lab values you provided...\n\n[Formatted, user-friendly response text from output_agent]",
  
  "safet_metadata": {
    "domain": "safety_filter",
    "final_message": "Educational content with safety guardrails...",
    "escalation_required": false,
    "escalation_text": "",
    "modifications": [
      {
        "rule": "diagnostic_language_removed",
        "detail": "Changed 'you have diabetes' to 'may suggest diabetes'"
      }
    ],
    "residual_flags": []
  }
}
```

### Fields Explained

- **developer_log**: Shows pipeline stages for debugging (GATEKEEPER → COORDINATOR → DOMAIN → SAFET → OUTPUT)
- **user_response**: Clean, formatted text for end users (from output_agent)
- **safet_metadata**: Complete SafetAgentOut object tracking all safety modifications

## Testing

### Quick Test
```bash
python src/agents_sdk/run_pipeline.py
```

### Comprehensive Test
```bash
python src/agents_sdk/run.py
```

### Test Diabetes Symptoms
```bash
python src/agents_sdk/test_diabetes_symptoms.py
```

## Existing Code Status

All your existing code continues to work:
- ✅ `run.py` - Updated to use safet-enabled orchestrator
- ✅ `run_safet.py` - Still works (legacy)
- ✅ `run_pipeline.py` - Simplified (no config toggle needed)
- ✅ `test_diabetes_symptoms.py` - Works unchanged
- ✅ `main.py` - Old pipeline unchanged (if you want non-safet version)

## Safety Modifications Tracked

The safet agent logs every change it makes:

| Rule | Description |
|------|-------------|
| `diagnostic_language_removed` | Removed/rephrased diagnosis statements |
| `prescriptive_language_removed` | Removed treatment/medication directives |
| `claim_neutralized` | Downgraded overconfident claims |
| `escalation_guidance_inserted` | Added emergency 911 guidance |
| `general_safety_adjustment` | Other safety-related modifications |

## Emergency Detection

Safet automatically detects red-flag symptoms:
- Chest pain
- Shortness of breath
- Stroke signs (sudden weakness, confusion, vision loss)
- Severe bleeding
- Suicidal ideation
- High fever with stiff neck

When detected:
- Sets `escalation_required: true`
- Adds standard 911 guidance to `final_message`
- Logs `escalation_guidance_inserted` modification

## Single Orchestrator Design

**Simplified architecture:**
- ✅ One orchestrator file: `orchestrator.py`
- ✅ Safet filter built-in, called for URGENT and ALLOW paths
- ✅ REDIRECT path skips safet (no medical content to filter)
- ✅ Output agent formats all responses for users
- ✅ Consistent behavior across all entry points

**Three Pipeline Paths:**
- **REDIRECT**: Out-of-scope → immediate rejection (safet skipped)
- **URGENT**: Emergency → safet → output (domain agents skipped)
- **ALLOW**: Full medical → coordinator → domain → safet → output

**Deprecated/Legacy:**
- `orchestrator_with_safet.py` - No longer needed (logic merged into orchestrator.py)
- `config.py` - No longer needed (safet always enabled)

## Validation

The safet logic has been reviewed and validated:
- ✅ Removes diagnostic language appropriately
- ✅ Removes prescriptive language appropriately
- ✅ Neutralizes overconfident medical claims
- ✅ Detects and escalates emergency symptoms
- ✅ Enforces educational boundaries consistently
- ✅ Tracks all modifications for audit trail
- ✅ Returns deterministic structured JSON output

## Next Steps

1. **Test the pipeline**: Run `python src/agents_sdk/run_pipeline.py`
2. **Review outputs**: Check that safet modifications are appropriate
3. **Monitor**: Review the `modifications` array in production logs
4. **Clean up**: Optionally delete `orchestrator_with_safet.py` (no longer used)
