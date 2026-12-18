#!/usr/bin/env bash
# update-lock.sh
#
# Regenerates nix/requirements.txt, nix/pyproject.toml and nix/uv.lock from
# nix/requirements.bak.txt — the pipeline nix/nixpython.md describes (step 1).
#
# Usage:
#   ./nix/update-lock.sh
#
# This script performs three operations:
#   1. uv pip compile: resolves requirements.bak.txt to requirements.txt
#   2. gen_toml: creates pyproject.toml with the dependency list
#   3. uv lock: generates uv.lock with hashes and exact versions
#
# Requirements:
#   - uv installed (it is: NixOS's uv, /run/current-system/sw/bin/uv)
#   - Network access to PyPI
#
# Note:
#   - requirements.bak.txt is the only editable file
#   - All other files are generated and should be committed to git — the committed
#     uv.lock plus package.nix's pinned fetchgit revs are what make `nix build`
#     deterministic (nix/nixpython.md, "Gotchas")

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Scream P100 lockfile update ==="
echo ""

# Step 1: Generate requirements.txt from requirements.bak.txt
echo "Step 1: Compiling requirements..."
uv pip compile requirements.bak.txt -o requirements.txt --upgrade --prerelease=allow
echo "  ✓ Generated requirements.txt"
echo ""

# Step 2: Generate pyproject.toml
echo "Step 2: Generating pyproject.toml..."
cat > pyproject.toml <<'PYPROJECT'
[project]
name = "scream"
version = "0.1.0"
description = "Scream P100's Python tooling (locked by uv2nix, see nix/nixpython.md)"
requires-python = ">=3.12"
dependencies = [
PYPROJECT

# Extract dependencies from requirements.txt (skip comments and empty lines)
grep -E "^[a-zA-Z]" requirements.txt | while read -r line; do
    # Remove version specifier for Python version conditions
    dep=$(echo "$line" | sed 's/==.*//; s/;.*//')
    version=$(echo "$line" | grep -oE "==[^ ]+" | head -1 | tr -d '=')

    # Handle Python version conditions
    if grep -q "python_version" requirements.txt; then
        python_cond=$(grep -A1 "$dep==" requirements.txt | grep -oE 'python_version >=? "[^"]+"')
        if [ -n "$python_cond" ]; then
            echo "    \"${dep}==${version}; ${python_cond}\"," >> pyproject.toml
        else
            echo "    \"${dep}==${version}\"," >> pyproject.toml
        fi
    else
        echo "    \"${dep}==${version}\"," >> pyproject.toml
    fi
done

cat >> pyproject.toml <<'PYPROJECT'
]

[tool.uv]
# No dev-dependencies: the repo's tests are stdlib unittest (engine-q35/serve_tests) and
# the protocol test (engine-q4e/serve/test_protocol.py) needs nothing beyond the stdlib.

[tool.uv.sources]
# No custom sources: every dependency above is a plain PyPI wheel.
PYPROJECT

echo "  ✓ Generated pyproject.toml"
echo ""

# Step 3: Generate uv.lock
echo "Step 3: Locking dependencies..."
uv lock
echo "  ✓ Generated uv.lock"
echo ""

echo "=== Update complete ==="
echo ""
echo "Generated files:"
echo "  - requirements.txt (intermediate)"
echo "  - pyproject.toml"
echo "  - uv.lock"
echo ""
echo "These files are now ready for nix build / nix develop (nix/package.nix's uv2nix block)"