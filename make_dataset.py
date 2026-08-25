import os
import random

# Ensure the data directory exists
os.makedirs('data', exist_ok=True)
output_path = os.path.join('data', 'input.txt')

print("Generating 2,000,000 lines of combined Python and JavaScript dataset...")

py_templates = [
    "def process_{name}({args}):\n    # Python auto-generated code\n    try:\n        if not {cond}:\n            raise ValueError('Invalid arguments')\n        result = [str(x).strip() for x in {data}.split() if x]\n        return {{'status': 'ok', 'data': result, 'code': 200}}\n    except Exception as err:\n        print(f'Error: {{err}}')\n        return {{'status': 'error', 'message': str(err)}}\n\n",
    "class {ClassName}:\n    def __init__(self, settings={{}}):\n        self.settings = settings\n        self.active = True\n        self.version = 1.0\n\n    def run(self, params):\n        return {{'running': True, 'params': params}}\n\n"
]

js_templates = [
    "function process{Name}({args}) {{\n    // JavaScript auto-generated code\n    try {{\n        if (!{cond}) {{\n            throw new Error('Invalid arguments');\n        }}\n        const result = {data}.split(' ').filter(Boolean);\n        return {{ status: 'ok', data: result, code: 200 }};\n    }} catch (err) {{\n        console.error(`Error: ${{err.message}}`);\n        return {{ status: 'error', message: err.message }};\n    }}\n}}\n\n",
    "class {ClassName} {{\n    constructor(settings = {{}}) {{\n        this.settings = settings;\n        this.active = true;\n        this.version = 1.0;\n    }}\n    run(params) {{\n        return {{ running: true, params }};\n    }}\n}}\n\n"
]

names = ['alpha', 'beta', 'gamma', 'delta', 'omega', 'matrix', 'stream', 'handler', 'engine', 'parser', 'loader']
classes = ['DataController', 'SystemManager', 'AppBuilder', 'ConfigParser', 'NetworkHandler', 'AuthService']

total_lines = 2000000
lines_written = 0

with open(output_path, 'w', encoding='utf-8') as f:
    while lines_written < total_lines:
        is_py = random.choice([True, False])
        if is_py:
            template = random.choice(py_templates)
            name = random.choice(names) + str(random.randint(100, 999))
            ClassName = random.choice(classes) + str(random.randint(10, 99))
            code = template.format(
                name=name,
                ClassName=ClassName,
                args="self, config, metadata",
                cond="config",
                data="str(metadata)"
            )
        else:
            template = random.choice(js_templates)
            Name = random.choice(names).capitalize() + str(random.randint(100, 999))
            ClassName = random.choice(classes) + str(random.randint(10, 99))
            code = template.format(
                Name=Name,
                ClassName=ClassName,
                args="config, metadata",
                cond="config",
                data="String(metadata)"
            )
        
        f.write(code)
        lines_written += code.count('\n')
        
        if lines_written % 100000 == 0:
            print(f"Progress: {lines_written:,} / {total_lines:,} lines generated...")

print(f"Dataset successfully created at {output_path} with ~{lines_written:,} lines!")