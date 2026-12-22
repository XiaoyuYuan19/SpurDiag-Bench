"""Merge K independent LeRobot v2.1 shard datasets into one.
Images are embedded as bytes in each episode parquet, so merging is a pure parquet+meta op:
renumber episode_index, global index, and remap task_index by task STRING. No image-dir juggling.

  python merge_shards.py --shard-root $LOCAL/hf/local --repo spurdiag_oracledemos_basket_holeout \
                         --n-shards 12 --out $LOCAL/hf/local/spurdiag_oracledemos_basket_holeout_MERGED
Then the caller moves _MERGED into place as the final repo.
"""
import argparse, glob, json, os, pathlib, shutil
import pyarrow.parquet as pq
import pyarrow as pa


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-root", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--n-shards", type=int, required=True)
    ap.add_argument("--suffix", default="_shard")  # shard dirs = <repo><suffix><k>
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    shard_dirs = [pathlib.Path(args.shard_root) / f"{args.repo}{args.suffix}{k}" for k in range(args.n_shards)]

    def nonempty(d):
        ep = d / "meta" / "episodes.jsonl"
        tk = d / "meta" / "tasks.jsonl"
        return d.exists() and ep.exists() and tk.exists() and ep.stat().st_size > 0

    skipped = [d.name for d in shard_dirs if not nonempty(d)]
    shard_dirs = [d for d in shard_dirs if nonempty(d)]
    if skipped:
        print(f"skip {len(skipped)} empty shards: {skipped}")
    assert shard_dirs, "no non-empty shard dirs found"

    out = pathlib.Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "data" / "chunk-000").mkdir(parents=True)
    (out / "meta").mkdir(parents=True)

    # global task map (task string -> new task_index), deterministic first-seen order across shards
    global_tasks = {}
    shard_taskmaps = []  # per shard: old_task_index -> string
    for d in shard_dirs:
        tm = {r["task_index"]: r["task"] for r in read_jsonl(d / "meta" / "tasks.jsonl")}
        shard_taskmaps.append(tm)
        for _, s in sorted(tm.items()):
            if s not in global_tasks:
                global_tasks[s] = len(global_tasks)

    ep_rows, stat_rows = [], []
    new_ep = 0
    running_idx = 0
    info_template = None

    for si, d in enumerate(shard_dirs):
        if info_template is None:
            info_template = json.loads((d / "meta" / "info.json").read_text())
        eps = read_jsonl(d / "meta" / "episodes.jsonl")
        stats = {r["episode_index"]: r for r in read_jsonl(d / "meta" / "episodes_stats.jsonl")}
        tm = shard_taskmaps[si]
        for ep in sorted(eps, key=lambda r: r["episode_index"]):
            old_ep = ep["episode_index"]
            pqf = d / "data" / "chunk-000" / f"episode_{old_ep:06d}.parquet"
            t = pq.read_table(pqf)
            n = t.num_rows
            # renumber columns
            frame_index = t.column("frame_index").to_pylist()
            t = t.set_column(t.schema.get_field_index("episode_index"), "episode_index",
                             pa.array([new_ep] * n, pa.int64()))
            t = t.set_column(t.schema.get_field_index("index"), "index",
                             pa.array([running_idx + fi for fi in frame_index], pa.int64()))
            old_ti = t.column("task_index").to_pylist()
            new_ti = [global_tasks[tm[ti]] for ti in old_ti]
            t = t.set_column(t.schema.get_field_index("task_index"), "task_index",
                             pa.array(new_ti, pa.int64()))
            pq.write_table(t, out / "data" / "chunk-000" / f"episode_{new_ep:06d}.parquet")
            # meta
            ep_rows.append({"episode_index": new_ep, "tasks": ep["tasks"], "length": n})
            st = dict(stats[old_ep]); st["episode_index"] = new_ep
            stat_rows.append(st)
            running_idx += n
            new_ep += 1

    write_jsonl(out / "meta" / "episodes.jsonl", ep_rows)
    write_jsonl(out / "meta" / "episodes_stats.jsonl", stat_rows)
    write_jsonl(out / "meta" / "tasks.jsonl",
                [{"task_index": i, "task": s} for s, i in sorted(global_tasks.items(), key=lambda kv: kv[1])])
    info = dict(info_template)
    info["total_episodes"] = new_ep
    info["total_frames"] = running_idx
    info["total_tasks"] = len(global_tasks)
    info["total_chunks"] = 1
    info["splits"] = {"train": f"0:{new_ep}"}
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=4))
    print(f"MERGED: {new_ep} episodes, {running_idx} frames, {len(global_tasks)} tasks -> {out}")


if __name__ == "__main__":
    main()
