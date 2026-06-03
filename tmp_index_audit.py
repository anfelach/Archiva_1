import json
from pathlib import Path
from collections import Counter

for domain in ['diabetes', 'hypertension']:
    meta_path = Path(f'index/{domain}/guidelines/meta.jsonl')
    titles = Counter()
    with open(meta_path, encoding='utf-8') as f:
        for line in f:
            row = json.loads(line.strip())
            t = row.get('title') or row.get('source') or 'unknown'
            titles[t] += 1
    print(f"\n=== {domain.upper()} index ({sum(titles.values())} chunks) ===")
    for title, count in titles.most_common():
        print(f"  {count:4d}  {title}")

# Now check if the threshold values actually appear in those chunks
print("\n\n=== DIABETES: threshold keywords in index ===")
meta_path = Path('index/diabetes/guidelines/meta.jsonl')
hits = []
with open(meta_path, encoding='utf-8') as f:
    for line in f:
        row = json.loads(line.strip())
        text = (row.get('text') or '').lower()
        title = (row.get('title') or '')[:60]
        if any(k in text for k in ['6.5%', 'hba1c', 'fasting glucose', '126', '100 mg', 'prediabetes', 'impaired fasting']):
            hits.append((title, row.get('text','')[:400]))
print(f"Found {len(hits)} chunks with threshold keywords")
for t, txt in hits[:4]:
    print(f"  [{t}]")
    print(f"  {txt[:300]}")
    print()

print("\n=== HYPERTENSION: threshold keywords in index ===")
meta_path = Path('index/hypertension/guidelines/meta.jsonl')
hits = []
with open(meta_path, encoding='utf-8') as f:
    for line in f:
        row = json.loads(line.strip())
        text = (row.get('text') or '').lower()
        title = (row.get('title') or '')[:60]
        if any(k in text for k in ['130/80', 'stage 1', 'stage 2', 'elevated blood pressure', '120/80', 'normal blood pressure', 'systolic 130', 'diastolic 80', 'hypertensive crisis', '180/120']):
            hits.append((title, row.get('text','')[:400]))
print(f"Found {len(hits)} chunks with threshold keywords")
for t, txt in hits[:4]:
    print(f"  [{t}]")
    print(f"  {txt[:300]}")
    print()
