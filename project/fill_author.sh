#!/usr/bin/env bash
# Fill author placeholders in paper.tex, proposal.tex, README.md.
# Usage:
#   ./fill_author.sh "Full Name" "Student ID" "your.email@softwarica.edu.np"
#
# Example:
#   ./fill_author.sh "Bipin Rimal" "12345678" "brimal@softwarica.edu.np"

set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 \"Full Name\" \"Student ID\" \"email\""
    exit 1
fi

NAME="$1"
SID="$2"
EMAIL="$3"

cd "$(dirname "$0")"

for f in paper.tex proposal.tex README.md; do
    if [ ! -f "$f" ]; then continue; fi
    # macOS sed requires '' after -i; Linux does not. This works on both via
    # writing to a temp then mv:
    sed -e "s|\[Your Full Name\]|${NAME}|g" \
        -e "s|\[Your Student ID\]|${SID}|g" \
        -e "s|\[your.email@softwarica.edu.np\]|${EMAIL}|g" \
        "$f" > "$f.tmp" && mv "$f.tmp" "$f"
    echo "[filled] $f"
done

echo "Now: pdflatex paper.tex && pdflatex paper.tex && pdflatex proposal.tex"
