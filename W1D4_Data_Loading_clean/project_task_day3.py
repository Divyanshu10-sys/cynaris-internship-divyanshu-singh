
import os

print("=== Searching for NumPy usage ===")

for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d != ".git" and d != "__pycache__"]

    for file in files:
        if file.endswith(".py"):
            path = os.path.join(root, file)

            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()

                if "import numpy" in content or "from numpy" in content:
                    print(f"NumPy found in: {path}")

            except Exception as e:
                print(f"Could not read {path}: {e}")

# Check Pandas usage
print("\n=== Searching for Pandas usage ===")

for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d != ".git" and d != "__pycache__"]

    for file in files:
        if file.endswith(".py"):
            path = os.path.join(root, file)

            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()

                if "import pandas" in content or "from pandas" in content:
                    print(f"Pandas found in: {path}")

            except Exception as e:
                print(f"Could not read {path}: {e}")

print("INPUT:      What goes in?")
print("PROCESS:    What transforms it?")
print("OUTPUT:     What comes out?")
