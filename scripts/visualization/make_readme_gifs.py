"""Animated GIFs of the final planner on navtest for the repository README: consecutive navtest frames (0.5 s apart) of
one drive, each frame showing the front-left / front / front-right cameras with the plan projected onto the road, and a
bird's-eye view with the 64 candidates the consistency rule chooses from (the mixture's 64 best: log p + 10 log
predicted score), the chosen plan (mixture + consistency rule n 64, the best navtest rule) and the logged human.
The title gives the logged speed (the car follows the recorded drive; the model only plans) and how far the plan and
the human get in 4 s.
Model: RL-3 rl3_b0.005_ep01 with its start model's sub-score heads (p3_aux_policy_ep03); scores: the official per-scene
navtest EPDMS of the chosen plans.

The drives illustrate typical situations and are chosen by fixed rules, without hand picking, on --window consecutive
navtest scenes. Only windows in which every plan scores at least --min-score qualify, so the GIFs show success cases,
not a random sample; failure cases are discussed in Chapter 6 of the thesis. At most one drive is taken per log, at
random among the qualifying windows (--seed).

- left_turn: heading change over the window of at least +60 deg.
- right_turn: heading change of at most -45 deg (at -60 deg, 16 windows turn far enough, but each has a plan below
  the minimum score).
- stop_and_go: speed below 0.3 m/s and above 5 m/s within the window.
- busy_traffic: among the qualifying windows, the top 10 % by the mean number of vehicles, pedestrians and bicycles
  within 30 m, with a mean speed above 2 m/s.

Needs the test sensor image mounted (squashfuse) and the environment of bashrc. CPU only.
  python scripts/visualization/make_readme_gifs.py --sensor-path <mount> --out-dir assets/readme
"""
import argparse
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pq", HERE / "plot_qualitative.py")
pq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pq)
plt = pq.plt
from navsim.agents.vision_llm_lora.vision_llm_lora_loss import aggregate_pdm_scores  # noqa: E402

FINAL = "mixture + EC n64"
CAND_COLOUR = "#9467bd"  # the mixture's colour (the candidates are the mixture's 64 best)


def chains_of(loader):
    """runs of consecutive navtest scenes (each scene's frame 0.5 s earlier is the previous scene's current frame)"""
    toks = set(loader.tokens)
    prev = {t: loader.scene_frames_dicts[t][2]["token"] for t in toks}
    nxt = {p: t for t, p in prev.items() if p in toks}
    out = []
    for s in sorted(t for t in toks if prev[t] not in toks):
        c = [s]
        while c[-1] in nxt:
            c.append(nxt[c[-1]])
        out.append(c)
    return out


def window_features(loader, w):
    cur = [loader.scene_frames_dicts[t][3] for t in w]
    yaw = np.unwrap([pq._yaw(f["ego2global_rotation"]) for f in cur])
    speed = np.array([np.hypot(*f["ego_dynamic_state"][:2]) for f in cur])
    busy = []
    for f in cur:
        b, n = np.asarray(f["anns"]["gt_boxes"]), np.asarray(f["anns"]["gt_names"])
        keep = np.isin(n, ["vehicle", "pedestrian", "bicycle"])
        busy.append(int((np.hypot(b[keep, 0], b[keep, 1]) < 30).sum()) if len(b) else 0)
    return {"turn": float(np.degrees(yaw[-1] - yaw[0])), "vmin": speed.min(), "vmax": speed.max(),
            "vmean": speed.mean(), "busy": float(np.mean(busy))}


def select(loader, score, window, min_score, rng):
    log_of = lambda t: loader.scene_frames_dicts[t][3]["log_name"]
    wins = []
    for c in chains_of(loader):
        for i in range(0, len(c) - window + 1):
            w = c[i: i + window]
            if all(t in score.index for t in w) and score.loc[w, "score"].min() >= min_score:
                wins.append((w, window_features(loader, w)))
    busy_cut = np.quantile([f["busy"] for _, f in wins], 0.9) if wins else 0
    rules = {"left_turn": lambda f: f["turn"] >= 60, "right_turn": lambda f: f["turn"] <= -45,
             "stop_and_go": lambda f: f["vmin"] < 0.3 and f["vmax"] > 5,
             "busy_traffic": lambda f: f["busy"] >= busy_cut and f["vmean"] > 2}
    chosen, used = {}, set()
    for cat, ok in rules.items():
        cand = [w for w, f in wins if ok(f) and log_of(w[0]) not in used]
        if not cand:
            print(f"{cat}: no window qualifies")
            continue
        w = cand[rng.integers(len(cand))]
        chosen[cat] = w
        used.add(log_of(w[0]))
        print(f"{cat}: {len(cand)} windows qualify; chosen {w[0]} ... {w[-1]} ({log_of(w[0])})", flush=True)
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sensor-path", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model", default="rl3_b0.005_ep01")
    p.add_argument("--scorer", default="p3_aux_policy_ep03")
    p.add_argument("--ec-folder", default="rl3_b0.005_ep01_own_ecseq_mix10_n64")
    p.add_argument("--window", type=int, default=16, help="consecutive scenes per GIF (0.5 s each)")
    p.add_argument("--min-score", type=float, default=0.8)
    p.add_argument("--n-cand", type=int, default=64)
    p.add_argument("--frame-ms", type=int, default=500, help="500 = real time")
    p.add_argument("--width-in", type=float, default=9.6, help="at 100 dpi: 960 px")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    score = pq.per_scene(f"{args.ec_folder}_argmax")
    rng = np.random.default_rng(args.seed)
    meta = pq.scene_loader(list(score.index), Path(args.sensor_path), frames=())  # all navtest scenes, no images
    chosen = select(meta, score, args.window, args.min_score, rng)
    loader = pq.scene_loader([t for w in chosen.values() for t in w], Path(args.sensor_path))
    rules = pq.Rules(args.model, args.scorer, args.ec_folder)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    index = ["# README GIFs", "", __doc__.split("\n  python")[0], "", "| GIF | first token | last token | log | EPDMS min / mean |",
             "|---|---|---|---|---|"]
    W = args.width_in
    cam_w = (W * 0.98 - 2 * 0.02 * W / 3) / 3
    cam_h = cam_w * (pq.CAM_CROP[1] - pq.CAM_CROP[0]) * 1080 / 1920
    for cat, toks in chosen.items():
        data = []
        for tok in toks:
            scene = loader.get_scene_from_token(tok)
            tr, _ = rules(tok)
            r, s = rules.model["row"][tok], rules.scorer["row"][tok]
            logits = pq.bf16(rules.model, "trajectory_logits", r)[0]
            total = aggregate_pdm_scores(pq.bf16(rules.scorer, "pdm_score_logits", s).sigmoid())[0]
            obj = logits.log_softmax(-1) + 10.0 * total.clamp_min(1e-6).log()
            top = obj.topk(args.n_cand).indices.numpy()
            data.append((scene, tr[FINAL], scene.get_future_trajectory().poses, rules.cb40[top].astype(float)))
        # one map window per GIF (forward to the right), around every frame's plan, human and candidates, 8:3
        allp = {f"{i}{k}": t for i, (_, plan, hum, cands) in enumerate(data)
                for k, t in [("p", plan), ("h", hum)] + [(f"c{j}", c) for j, c in enumerate(cands)]}
        lim = pq.bev_extent(allp, min_fwd=60.0, min_lat=22.5, margin=4.0, ratio=(0.375, 0.375))
        map_h = W * 0.98 * pq.map_ratio(lim)
        rows = [pq.CAM_LABEL_H, cam_h, 0.46, map_h, 0.22]  # title: two lines
        frames = []
        with tempfile.TemporaryDirectory() as tmp:
            for i, (tok, (scene, plan, hum, cands)) in enumerate(zip(toks, data)):
                fr = scene.frames[scene.scene_metadata.num_history_frames - 1]
                fig = plt.figure(figsize=(W, sum(rows) / 0.985), dpi=100)
                gs = fig.add_gridspec(len(rows), 1, height_ratios=rows, hspace=0)
                pq.three_cameras(pq.camera_row(fig, gs[1, 0], fontsize=8), fr, {"human": hum, FINAL: plan})
                ax = fig.add_subplot(gs[3, 0])
                pq.draw_bev(ax, scene, {"human": hum, FINAL: plan}, None, lim=lim)
                for c in cands:  # drawn after draw_bev (already in the forward-right frame), below the plans
                    pts = pq.densify(c, 6)
                    ax.plot(pts[:, 0], pts[:, 1], color=CAND_COLOUR, linewidth=0.6, alpha=0.35, zorder=24)
                row = score.loc[tok]
                v = float(np.hypot(*fr.ego_status.ego_velocity[:2]))
                cmd = pq.COMMANDS.get(int(np.argmax(fr.ego_status.driving_command)), "?")
                # the car moves at the logged (human) speed; how fast the model wants to go is its plan's length
                d_plan, d_hum = float(np.linalg.norm(plan[-1, :2])), float(np.linalg.norm(hum[-1, :2]))
                ax.set_title(f"t = {i * 0.5:4.1f} s   ·   speed {v:4.1f} m/s   ·   command: {cmd}   ·   "
                             f"EPDMS {pq.fmt_scores(row)}\n4 s ahead: plan {d_plan:4.1f} m, human {d_hum:4.1f} m",
                             fontsize=8.5, pad=4, linespacing=1.4)
                hs = [plt.Line2D([], [], color=pq.STYLE[FINAL][0], linewidth=2.0),
                      plt.Line2D([], [], color=CAND_COLOUR, linewidth=1.0, alpha=0.6),
                      plt.Line2D([], [], color="black", linestyle="--", linewidth=1.4)]
                lab = ["plan (mixture + consistency rule)", f"its {args.n_cand} candidates", "human (logged)"]
                lax = fig.add_subplot(gs[4, 0])
                lax.axis("off")
                lax.legend(hs, lab, ncol=3, loc="center", frameon=False, fontsize=8, handlelength=1.8,
                           columnspacing=1.6)
                fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.005)
                f = Path(tmp) / f"{i:03d}.png"
                fig.savefig(f, dpi=100)
                plt.close(fig)
                frames.append(Image.open(f).convert("RGB"))
            # one adaptive palette per frame with dithering: a shared palette washed out the camera images (the
            # map's few flat colours are reproduced exactly either way, so nothing flickers)
            gif = [im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
                   for im in frames]
            out = args.out_dir / f"{cat}.gif"
            gif[0].save(out, save_all=True, append_images=gif[1:], duration=args.frame_ms, loop=0, optimize=True)
        sc = score.loc[toks, "score"]
        index.append(f"| `{out.name}` | {toks[0]} | {toks[-1]} | {loader.scene_frames_dicts[toks[0]][3]['log_name']} | "
                     f"{sc.min():.2f} / {sc.mean():.2f} |")
        print(out, f"{out.stat().st_size / 1e6:.1f} MB", flush=True)
    (args.out_dir / "index.md").write_text("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
