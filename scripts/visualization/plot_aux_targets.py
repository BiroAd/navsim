"""
Thesis figure: the auxiliary decoder's targets for one navtrain scene, next to the data they are computed from.

  top:    front-left, front and front-right cameras (context only; the targets use no sensor data)
  bottom: (a) the nuPlan HD map around the ego and the annotated boxes of the current frame, in the ego frame, drawn
              in the colours of the targets: drivable surface (as in c), lanes and intersections (road in b),
              walkways, lane centrelines (dashed), objects;
          (b) BEV semantics, (c) drivable area, (d) lane travel direction: the rasterized targets, computed here
              with VisionLLMLoRAAuxTargetBuilder and the config's semantic classes (the code that cached the training
              targets) and checked cell by cell against the cached training targets (--maps)

Grid: x = -16..64 m forward (up), y = 32..-32 m (left to right), 0.5 m cells. Needs the navtrain sensor image mounted:
  source bashrc
  squashfuse $OPENSCENE_DATA_ROOT/images/navtrain_sensor_blobs.sqfs <mount>
  OMP_NUM_THREADS=4 PYTHONPATH=scripts/visualization python scripts/visualization/plot_aux_targets.py \
      --sensor-path <mount> --tokens bc1209666a485012 --out-dir $NAVSIM_EXP_ROOT/thesis_figures/aux_targets \
      --cache-dir $NAVSIM_EXP_ROOT/thesis_figures/aux_targets/scene_cache
  fusermount -u <mount>
With --cache-dir the loaded scene is kept (one pickle per token), so re-plotting needs neither the mount nor the map.
Writes <out-dir>/aux_targets_<token>.{pdf,png}.
"""
import argparse
import os
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.patches import Polygon as PolygonPatch  # noqa: E402

from plot_aux_maps import BINS, COLORS, EXTENT, NAMES, NO_LANE, bev_ax, loader_for, show_sem  # noqa: E402

GEOMETRY_VERSION = 2  # cached pickles from an older load() lack keys and are reloaded
DRIVABLE = "#9fd39f"
DRIVABLE_CMAP = ListedColormap(["#ffffff", DRIVABLE])
# Cyclic lane-direction map through Okabe-Ito hues (colour-blind safe), saturated at every angle so the ego's own
# direction (blue) stands out on the white off-lane background: opposite purple, to the right orange, to the left green.
HEADING_CMAP = LinearSegmentedColormap.from_list(
    "heading", [(0.0, "#CC79A7"), (0.25, "#E69F00"), (0.5, "#0072B2"), (0.75, "#009E73"), (1.0, "#CC79A7")]
)
HEADING_CMAP.set_bad("white")
CAMERAS = [("cam_l0", "front left"), ("cam_f0", "front"), ("cam_r0", "front right")]
BOX_COLORS = {"static object": COLORS[4], "vehicle": COLORS[5], "pedestrian": COLORS[6]}
CELL_PX = 8  # each 0.5 m cell is drawn as CELL_PX x CELL_PX pixels, so resampling to the output dpi keeps it square


def cells(m):
    """Target map with each cell repeated CELL_PX times per axis (values unchanged; sharp cell edges in PNG and PDF)."""
    return np.repeat(np.repeat(m, CELL_PX, axis=0), CELL_PX, axis=1)


def load(token, log, sensor_path):
    """Cameras, ego-frame map geometry and annotated boxes, and the targets of the token's current frame."""
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.maps.abstract_map import SemanticMapLayer as L

    from navsim.agents.vision_llm_lora.vision_llm_lora_config import VisionLLMLoRAConfig
    from navsim.agents.vision_llm_lora.vision_llm_lora_features import (
        _DRIVABLE_POLYGON_LAYERS,
        VisionLLMLoRAAuxTargetBuilder,
    )
    from navsim.common.enums import BoundingBoxIndex as B
    from navsim.planning.scenario_builder.navsim_scenario_utils import tracked_object_types

    scene = loader_for([token], [log], sensor_path).get_scene_from_token(token)
    classes = VisionLLMLoRAConfig().bev_semantic_classes
    builder = VisionLLMLoRAAuxTargetBuilder(semantic_classes=classes)
    targets = {k: v.numpy() for k, v in builder.compute_targets(scene).items()}

    frame = scene.frames[scene.scene_metadata.num_history_frames - 1]
    ego = StateSE2(*frame.ego_status.ego_pose)
    local = lambda xy: builder._to_local(np.asarray(xy)[:, :2], ego)  # noqa: E731

    def objects(layers):
        return scene.map_api.get_proximal_map_objects(point=ego.point, radius=builder._radius, layers=list(layers))

    def outlines(shapes):
        return [local(np.asarray(part.exterior.coords)) for s in shapes for part in getattr(s, "geoms", [s])]

    def polygons(layers):
        objs = objects(layers)
        return outlines([obj.polygon for layer in layers for obj in objs[layer]])

    # As VisionLLMLoRAAuxTargetBuilder: drivable = roadblocks, intersections, car parks + lanes of roadblock connectors.
    connectors = objects([L.ROADBLOCK_CONNECTOR])[L.ROADBLOCK_CONNECTOR]
    lane_layers = [L.LANE, L.LANE_CONNECTOR]
    lanes = objects(lane_layers)
    geometry = {
        "version": GEOMETRY_VERSION,
        "drivable": polygons(_DRIVABLE_POLYGON_LAYERS)
        + outlines([e.polygon for c in connectors for e in c.interior_edges]),
        "lanes": polygons([L.LANE]),
        "intersections": polygons([L.INTERSECTION]),
        "walkways": polygons([L.WALKWAYS]),
        "centrelines": [local(np.asarray(o.baseline_path.linestring.coords)) for ly in lane_layers for o in lanes[ly]],
    }
    type_to_name = {t: NAMES[label] for label, (kind, types) in classes.items() if kind == "box" for t in types}
    boxes = []
    for name, box in zip(frame.annotations.names, frame.annotations.boxes):
        cls = type_to_name.get(tracked_object_types[name])
        if cls is not None:
            ob = OrientedBox(StateSE2(box[B.X], box[B.Y], box[B.HEADING]), box[B.LENGTH], box[B.WIDTH], box[B.HEIGHT])
            boxes.append((cls, np.asarray(ob.geometry.exterior.coords)[:, :2]))  # annotations: ego frame
    cams = {name: getattr(frame.cameras, name).image for name, _ in CAMERAS}
    return dict(cameras=cams, geometry=geometry, boxes=boxes, targets=targets)


def show_vector(ax, geometry, boxes):
    """
    Ego-frame (x forward, y left) geometry on the raster panels' axes (horizontal = y, flipped: left = +y), drawn in
    the order the semantic classes are rasterized (later over earlier).
    """
    def poly(xy, **kw):
        ax.add_patch(PolygonPatch(xy[:, ::-1], closed=True, **kw))

    for xy in geometry["drivable"]:
        poly(xy, facecolor=DRIVABLE, edgecolor="none", zorder=1)
    for xy in geometry["intersections"]:
        poly(xy, facecolor=COLORS[1], edgecolor="none", zorder=2)
    for xy in geometry["lanes"]:
        poly(xy, facecolor=COLORS[1], edgecolor="#8c8c8c", lw=0.35, zorder=2)
    for xy in geometry["walkways"]:
        poly(xy, facecolor=COLORS[2], edgecolor="none", zorder=3)
    for xy in geometry["centrelines"]:
        ax.plot(xy[:, 1], xy[:, 0], color=COLORS[3], lw=0.5, ls=(0, (3, 1.5)), zorder=4)
    for cls, xy in boxes:
        poly(xy, facecolor=BOX_COLORS[cls], edgecolor="black", lw=0.35, zorder=5)
    bev_ax(ax, "")
    # 10 m scale bar, bottom left (left = +y)
    ax.plot([30, 20], [-13, -13], color="black", lw=1.2, solid_capstyle="butt", zorder=6)
    ax.text(25, -11.6, "10 m", ha="center", va="bottom", fontsize=6.5, zorder=6)


def show_heading(ax, m):
    a = np.where(m == NO_LANE, np.nan, (m.astype(float) + 0.5) / BINS * 360 - 180)  # bin centres, degrees
    im = ax.imshow(a, origin="lower", extent=EXTENT, cmap=HEADING_CMAP, vmin=-180, vmax=180, interpolation="nearest")
    bev_ax(ax, "")
    return im


def make_figure(token, data, out_dir: Path):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "image.composite_image": False,
        "savefig.dpi": 300,
        "font.size": 8,
    })
    t = data["targets"]
    # Layout in inches (axes placed explicitly: the camera and map aspect ratios fix every height).
    W, margin, gap = 6.3, 0.03, 0.08
    pw = (W - 2 * margin - 3 * gap) / 4  # map panel width
    ph = pw * (EXTENT[3] - EXTENT[2]) / (EXTENT[0] - EXTENT[1])
    cam_h, cam_w = data["cameras"]["cam_f0"].shape[:2]
    cw = (W - 2 * margin - 2 * 0.05) / 3
    ch = cw * (0.97 - 0.30) * cam_h / cam_w  # rows kept as plot_aux_maps.camera
    rows = [margin, 0.15, ch, 0.07, 0.19, ph, 0.1, 0.5, margin]  # top to bottom
    H = sum(rows)
    fig = plt.figure(figsize=(W, H))

    def axes(x, top, w, h):  # inches from the top-left corner
        return fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H])

    top = margin + 0.15
    for j, (name, lab) in enumerate(CAMERAS):
        ax = axes(margin + j * (cw + 0.05), top, cw, ch)
        ax.imshow(data["cameras"][name])
        ax.set_ylim(cam_h * 0.97, cam_h * 0.30)
        ax.axis("off")
        ax.set_title(lab, fontsize=7.5, pad=2)
    top += ch + 0.07 + 0.19
    axs = [axes(margin + k * (pw + gap), top, pw, ph) for k in range(4)]
    show_vector(axs[0], data["geometry"], data["boxes"])
    show_sem(axs[1], cells(t["bev_semantic_map"]), "")
    axs[2].imshow(cells(t["drivable_area_map"]), origin="lower", extent=EXTENT, cmap=DRIVABLE_CMAP, vmin=0, vmax=1,
                  interpolation="nearest")
    bev_ax(axs[2], "")
    im = show_heading(axs[3], cells(t["lane_heading_map"]))
    titles = ["(a) HD map and objects", "(b) BEV semantics", "(c) drivable area", "(d) lane direction"]
    for ax, title in zip(axs, titles):
        ax.set_aspect("auto")
        ax.set_title(title, fontsize=8, pad=3)
        for s in ax.spines.values():
            s.set_linewidth(0.5)

    # One legend for (a)-(c): the map in (a) uses the target colours.
    top += ph + 0.1
    lax = axes(margin, top, 4.0, 0.42)
    lax.axis("off")
    handles = [
        Patch(facecolor=COLORS[1], edgecolor="0.5", lw=0.4, label="road (lanes, intersections)"),
        Patch(facecolor=COLORS[2], edgecolor="0.5", lw=0.4, label="walkway"),
        Line2D([], [], color=COLORS[3], lw=1.0, label="lane centreline (dashed in a)"),
        Patch(facecolor=DRIVABLE, edgecolor="0.5", lw=0.4, label="drivable surface"),
        Patch(facecolor=COLORS[5], edgecolor="0.5", lw=0.4, label="vehicle"),
        Patch(facecolor=COLORS[6], edgecolor="0.5", lw=0.4, label="pedestrian"),
        Patch(facecolor=COLORS[4], edgecolor="0.5", lw=0.4, label="static object"),
        Patch(facecolor="#d62728", edgecolor="black", lw=0.4, label="ego vehicle (drives upwards)"),
    ]
    lax.legend(handles=handles, loc="upper left", ncol=3, frameon=False, fontsize=6.8, borderaxespad=0, borderpad=0,
               handlelength=1.4, columnspacing=1.0, labelspacing=0.35)
    cax = axes(W - margin - pw - 0.05, top + 0.04, pw, 0.09)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([-180, -90, 0, 90, 180])
    cb.set_ticklabels(["opp.", "right", "same", "left", "opp."])
    cb.set_label("(d) lane direction vs. ego heading\nwhite: no lane", fontsize=6.8, labelpad=1,
                 linespacing=1.1)
    cb.ax.tick_params(labelsize=6.3, pad=1, length=2)
    cb.outline.set_linewidth(0.4)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"aux_targets_{token}.{ext}")
        print(out_dir / f"aux_targets_{token}.{ext}", flush=True)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", nargs="+", required=True)
    p.add_argument("--maps", type=Path, default=None,
                   help="maps_<name>.npz of eval_aux_maps.py: gives each token's log, and its targets (read from the "
                        "training target cache) are checked against the ones computed here "
                        "(default $NAVSIM_EXP_ROOT/aux_eval/maps_p3_aux_ep05.npz)")
    p.add_argument("--sensor-path", default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    maps = np.load(args.maps or Path(os.environ["NAVSIM_EXP_ROOT"]) / "aux_eval/maps_p3_aux_ep05.npz")
    tokens = list(maps["token"])
    for token in args.tokens:
        i = tokens.index(token)
        cached = args.cache_dir / f"{token}.pkl" if args.cache_dir else None
        data = pickle.loads(cached.read_bytes()) if cached is not None and cached.exists() else None
        if data is None or data["geometry"].get("version") != GEOMETRY_VERSION:
            if args.sensor_path is None:
                raise SystemExit(f"{token}: not cached (or cached by an older version), --sensor-path needed")
            data = load(token, maps["log"][i], args.sensor_path)
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(pickle.dumps(data))
        for key, saved in [("bev_semantic_map", "sem_target"), ("drivable_area_map", "drv_target"),
                           ("lane_heading_map", "head_target")]:
            same = np.array_equal(data["targets"][key], maps[saved][i])
            print(f"{token} {key}: {'identical to' if same else 'DIFFERS from'} the cached training target")
        make_figure(token, data, args.out_dir)


if __name__ == "__main__":
    main()
