import json
from pathlib import Path
from collections import defaultdict

meta_path = Path('index/cholesterol/guidelines/meta.jsonl')

# Count chunks per document and search AHA/ACC specifically
aha_hits = []
esc_hits = []
all_class_hits = []

keywords = [
    'desirable', 'near optimal', 'near-optimal', 'borderline high',
    'optimal', '<100', '<70', '<130', '<160', '<190',
    '100 to 129', '130 to 159', '160 to 189',
    'ldl-c category', 'ldl category', 'cholesterol category',
    'classification', 'table 1', 'table 2', 'table 3'
]

with open(meta_path, encoding='utf-8') as f:
    for line in f:
        row = json.loads(line.strip())
        text = (row.get('text') or '').lower()
        title = row.get('title') or row.get('source') or ''
        
        # Search AHA/ACC 2018
        if '2018' in title and 'AHA' in title:
            if any(k in text for k in ['desirable', 'near optimal', 'near-optimal', 'borderline', 'optimal ldl', 'ldl category', 'table']):
                aha_hits.append(row.get('text','')[:500])
        
        # Search ESC/EAS 2019
        if '2019' in title and 'ESC' in title:
            if any(k in text for k in ['very high', 'high risk', 'ldl-c <', 'ldl-c goal', 'target ldl', 'classification']):
                esc_hits.append(row.get('text','')[:500])

print(f"=== 2018 AHA/ACC hits: {len(aha_hits)} ===")
for t in aha_hits[:6]:
    print(t)
    print()

print(f"\n=== 2019 ESC/EAS hits: {len(esc_hits)} ===")
for t in esc_hits[:6]:
    print(t)
    print()
