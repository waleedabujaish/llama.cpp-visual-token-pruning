#!/usr/bin/env python3
"""Replace local account names in recorded file paths by placeholders.

Raw logs and result files record the absolute paths of the machine they were made on, and
those paths contain the account name of the person who ran them. This script replaces the
name in the two forms in which it occurs,

    /Users/<name>      ->  /Users/<placeholder>
    -Users-<name>-     ->  -Users-<placeholder>-     (a path written with dashes)

and changes nothing else. It works on bytes, so line endings and every other character of a
file are preserved. It skips .git, .venv, models/ and scratch/ (untracked working folders).

    python scripts/sanitize_paths.py --name <account>=<placeholder> [--name ...] [--check] [ROOT]

--check only reports: it exits with status 1 if a name is still present. Without --check the
files are rewritten in place and a summary is printed. The public copies of this repository
were made with two --name arguments (see SANITIZATION.md); the original records are kept
privately by the author.
"""

import argparse
import os
import re
import sys


def patterns(pairs):
    out = []
    for name, placeholder in pairs:
        n = re.escape(name.encode())
        out.append((re.compile(rb"(?<=/Users/)" + n + rb"(?![A-Za-z0-9_])"), placeholder.encode()))
        out.append((re.compile(rb"(?<=-Users-)" + n + rb"(?=-)"), placeholder.encode()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=".")
    ap.add_argument("--name", action="append", required=True, metavar="ACCOUNT=PLACEHOLDER")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    pairs = [tuple(x.split("=", 1)) for x in args.name]
    pats = patterns(pairs)
    leftovers = [re.compile(re.escape(n.encode())) for n, _ in pairs]
    n_files = n_repl = n_left = 0
    for d, dirs, files in os.walk(args.root):
        dirs[:] = [x for x in dirs if x not in (".git", "__pycache__", ".venv", "models", "scratch")]
        for f in files:
            p = os.path.join(d, f)
            if os.path.islink(p):
                continue
            with open(p, "rb") as fh:
                data = fh.read()
            new, k = data, 0
            for rx, ph in pats:
                new, c = rx.subn(ph, new)
                k += c
            n_left += sum(len(rx.findall(new)) for rx in leftovers)
            if k and not args.check:
                with open(p, "wb") as fh:
                    fh.write(new)
            if k:
                n_files += 1
                n_repl += k
    verb = "would replace" if args.check else "replaced"
    print(f"{verb} {n_repl} occurrences in {n_files} files; occurrences of a name outside a path: {n_left}")
    sys.exit(1 if (args.check and (n_repl or n_left)) or (not args.check and n_left) else 0)


if __name__ == "__main__":
    main()
