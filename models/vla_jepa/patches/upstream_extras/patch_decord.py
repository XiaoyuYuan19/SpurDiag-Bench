import glob
import re

root = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/vla_jepa/starVLA/dataloader"
for f in glob.glob(root + "/**/*.py", recursive=True):
    s = open(f).read()
    orig = s
    # top-level `from decord import X` -> guarded
    s = re.sub(
        r"^from decord import (.+)$",
        lambda m: (
            "try:\n    from decord import " + m.group(1)
            + "\nexcept Exception:\n    " + m.group(1).split(" as ")[-1].strip() + " = None"
        ),
        s, flags=re.M,
    )
    # top-level `import decord` -> guarded
    s = re.sub(
        r"^import decord\s*$",
        "try:\n    import decord\nexcept Exception:\n    decord = None",
        s, flags=re.M,
    )
    if s != orig:
        open(f, "w").write(s)
        import ast
        ast.parse(s)
        print("patched + parses:", f)
print("done")
