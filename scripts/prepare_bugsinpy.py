import os
import json

# Path to your BugsInPy clone
bugsinpy_path = "C:/Users/HUAWEI/FineTune-CodeLLaMA-Debugger/BugsInPy"

output = []

for project in os.listdir(bugsinpy_path):
    project_path = os.path.join(bugsinpy_path, project)
    if not os.path.isdir(project_path):
        continue

    for bug_id in os.listdir(project_path):
        bug_path = os.path.join(project_path, bug_id)
        if not os.path.isdir(bug_path):
            continue

        buggy_file = os.path.join(bug_path, "buggy", "buggy.py")
        fixed_file = os.path.join(bug_path, "fixed", "fixed.py")

        if os.path.exists(buggy_file) and os.path.exists(fixed_file):
            with open(buggy_file, "r", encoding="utf-8") as f_buggy:
                buggy_code = f_buggy.read()

            with open(fixed_file, "r", encoding="utf-8") as f_fixed:
                fixed_code = f_fixed.read()

            output.append({
                "buggy_code": buggy_code,
                "fixed_code": fixed_code
            })

# Save into a clean dataset
with open("scripts/bugsinpy_dataset.json", "w", encoding="utf-8") as f_out:
    json.dump(output, f_out, indent=2)

print(f"✅ Extracted {len(output)} buggy/fixed examples!")
