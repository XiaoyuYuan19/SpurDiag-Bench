"""Replace cluster-specific absolute paths by env.sh variables and drop Slurm account lines.
Run from the repository root. Idempotent."""
import os
import re
import sys

# (regex on the path, shell variable, python env key)
RULES = [
    (r"/scratch/project_2019711/xyuan/SpurDiag-Bench", "SPURDIAG_ROOT"),
    (r"/scratch/project_2019711/xyuan/hf_cache", "HF_HOME"),
    (r"/users/xyuan", "HOME"),
    (r"/scratch/project_2019711/xyuan", "SPURDIAG_SCRATCH"),
]
PATH_RE = re.compile("|".join(f"(?:{p})" for p, _ in RULES))


def var_for(path):
    for p, v in RULES:
        if re.fullmatch(p, path):
            return v
    raise AssertionError(path)


def rewrite_shell(s):
    s = PATH_RE.sub(lambda m: "${%s}" % var_for(m.group(0)), s)
    s = re.sub(r"^#SBATCH\s+(--account|-A)[= ].*\n", "", s, flags=re.M)
    s = re.sub(r"\s(--account=|-A )project_\d+", "", s)
    return s


def rewrite_text(s):
    return PATH_RE.sub(lambda m: "${%s}" % var_for(m.group(0)), s)


# python: handle f-strings and plain strings separately
PY_FSTR = re.compile(r"""(?P<pre>\bf(?P<q>["']))(?P<body>(?:(?!(?P=q)).)*?)(?P=q)""")
PY_STR = re.compile(r"""(?<![fF\w])(?P<q>["'])(?P<path>(?:/scratch/project_2019711/xyuan|/users/xyuan)[^"'\s]*)(?P=q)""")


def rewrite_python(s):
    changed = False

    def fsub(m):
        nonlocal changed
        body = m.group("body")
        if not PATH_RE.search(body):
            return m.group(0)
        changed = True
        body2 = PATH_RE.sub(lambda mm: "{os.environ['%s']}" % var_for(mm.group(0)), body)
        return m.group("pre") + body2 + m.group("q")

    s = PY_FSTR.sub(fsub, s)

    def psub(m):
        nonlocal changed
        changed = True
        q, path = m.group("q"), m.group("path")
        mm = PATH_RE.match(path)
        var, rest = var_for(mm.group(0)), path[mm.end():]
        expr = 'os.environ["%s"]' % var
        return expr + (f" + {q}{rest}{q}" if rest else "")

    s = PY_STR.sub(psub, s)
    if changed and not re.search(r"^\s*import os\b|^\s*import .*\bos\b|^from os\b", s, re.M):
        # insert after the module docstring / __future__ imports
        lines = s.split("\n")
        i = 0
        if lines and lines[0].startswith(('"""', "'''")):
            q = lines[0][:3]
            if lines[0].count(q) >= 2 and len(lines[0]) > 3:
                i = 1
            else:
                i = next(k for k in range(1, len(lines)) if q in lines[k]) + 1
        while i < len(lines) and (lines[i].startswith("from __future__") or lines[i].strip() == "" or lines[i].startswith("#")):
            i += 1
        lines.insert(i, "import os")
        s = "\n".join(lines)
    return s


def main():
    n = 0
    for root, _, files in os.walk("."):
        if ".git" in root:
            continue
        for fn in files:
            p = os.path.join(root, fn)
            ext = os.path.splitext(fn)[1]
            try:
                s = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            if not (PATH_RE.search(s) or re.search(r"--account|^#SBATCH\s+-A", s, re.M)):
                continue
            if ext in (".sh", ".sbatch", ".slurm") or fn.endswith(".template"):
                t = rewrite_shell(s)
            elif ext == ".py":
                t = rewrite_python(s)
            elif ext in (".yaml", ".yml", ".md", ".txt", ".patch", ".diff", ".json"):
                t = rewrite_text(s)
            else:
                continue
            if t != s:
                open(p, "w", encoding="utf-8").write(t)
                n += 1
    print("rewritten files:", n)


if __name__ == "__main__":
    main()
