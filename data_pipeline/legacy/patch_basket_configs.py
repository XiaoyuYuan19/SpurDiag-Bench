"""Add two basket TrainConfigs cloned from existing ones:
  pi05_libero_basket_frozenact  <- clone of pi05_libero_oracle_holeout_frozenact (FREEZE action)
  pi05_libero_basket_lora       <- clone of pi05_libero_oracle_lora           (TRAIN action)
Both: data repo_id -> local/spurdiag_oracledemos_basket, num_train_steps -> 1000.
Idempotent.
"""
import pathlib, re

F = pathlib.Path("/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openpi/src/openpi/training/config.py")
s = F.read_text()

if 'name="pi05_libero_basket_frozenact"' in s:
    print("already patched"); raise SystemExit(0)


def extract_block(text, name):
    anchor = f'    TrainConfig(\n        name="{name}",'
    start = text.index(anchor)
    # find the closing "    ),\n" at TrainConfig indentation after start
    i = start
    while True:
        i = text.index("\n    ),\n", i + 1)
        # ensure this is the TrainConfig close (next non-space char sequence)
        break
    end = i + len("\n    ),\n")
    return text[start:end]


def clone(block, new_name, new_repo, new_steps):
    b = block
    b = b.replace(re.search(r'name="([^"]+)"', b).group(0), f'name="{new_name}"', 1)
    b = re.sub(r'repo_id="[^"]+"', f'repo_id="{new_repo}"', b, count=1)
    b = re.sub(r'num_train_steps=[\d_]+', f'num_train_steps=1_000', b, count=1)
    return b


froz = extract_block(s, "pi05_libero_oracle_holeout_frozenact")
lora = extract_block(s, "pi05_libero_oracle_lora")

new_froz = clone(froz, "pi05_libero_basket_frozenact", "local/spurdiag_oracledemos_basket", 1000)
new_lora = clone(lora, "pi05_libero_basket_lora", "local/spurdiag_oracledemos_basket", 1000)

# insert right before the oracle_lora block
insert_at = s.index('    TrainConfig(\n        name="pi05_libero_oracle_lora",')
s2 = s[:insert_at] + new_froz + new_lora + s[insert_at:]
F.write_text(s2)

# verify
chk = F.read_text()
for n in ["pi05_libero_basket_frozenact", "pi05_libero_basket_lora"]:
    assert f'name="{n}"' in chk, n
print("patched OK:")
for n in ["pi05_libero_basket_frozenact", "pi05_libero_basket_lora"]:
    blk = extract_block(chk, n)
    import re as _re
    repo = _re.search(r'repo_id="([^"]+)"', blk).group(1)
    steps = _re.search(r'num_train_steps=([\d_]+)', blk).group(1)
    frz = "frozen-action" if 'nnx.All(nnx_utils.PathRegex(".*llm.*")' in blk else "get_freeze_filter(train-action)"
    print(f"  {n}: repo={repo} steps={steps} freeze={frz}")
