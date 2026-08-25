from datasets import load_dataset
import os
import random

os.makedirs('data', exist_ok=True)
output_path = os.path.join('data', 'input.txt')

print("1. Downloading real-world code from Hugging Face...")
try:
    dataset = load_dataset("flytech/python-codes-25k", split="train")
    real_codes = []
    for item in dataset:
        text = item.get('output', '') or item.get('text', '')
        if text:
            real_codes.append(text)
    print(f"Loaded {len(real_codes):,} real code snippets.")
except Exception as e:
    print(f"Note: Could not download online dataset ({e}), using generated data only.")
    real_codes = []

print("2. Generating synthetic structured templates (Python, JS, & Security patterns)...")
py_js_templates = [
    # Python template
    "def secure_{name}({args}):\n    try:\n        if not {cond}:\n            raise ValueError('Security validation failed')\n        return {{'status': 'secure', 'data': {data}}}\n    except Exception as err:\n        print(f'Audit Error: {{err}}')\n        return {{'status': 'error'}}\n\n",
    # JavaScript template
    "function secure{Name}({args}) {{\n    try {{\n        if (!{cond}) {{\n            throw new Error('Security validation failed');\n        }}\n        return {{ status: 'secure', data: {data} }};\n    }} catch (err) {{\n        console.error(`Audit Error: ${{err.message}}`);\n        return {{ status: 'error' }};\n    }}\n}}\n\n"
]

names = ['auth', 'token', 'query', 'parser', 'sanitizer', 'validator']
synthetic_codes = []
for _ in range(50000): # Generates 50k clean structured patterns
    is_py = random.choice([True, False])
    template = py_js_templates[0] if is_py else py_js_templates[1]
    name = random.choice(names) + str(random.randint(100, 999))
    code = template.format(
        name=name,
        Name=name.capitalize(),
        args="input_data, context",
        cond="input_data",
        data="str(input_data)"
    )
    synthetic_codes.append(code)

print("3. Combining real and synthetic datasets into data/input.txt...")
with open(output_path, 'w', encoding='utf-8') as f:
    # Write real codes first
    for code in real_codes:
        f.write(code + "\n\n")
    # Write synthetic structural templates next
    for code in synthetic_codes:
        f.write(code)

print(f"Hybrid dataset successfully created at {output_path}!")