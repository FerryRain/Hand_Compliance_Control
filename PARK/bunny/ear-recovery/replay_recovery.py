"""Play both recorded bunny trajectories at the same time and camera angle."""
import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from evaluate_recovery import BASE, CASE, OBJECT, SECONDS, SEED
from Module.wrist_active import supported_field_video as film
from Module.wrist_active.history import read_model
from PARK.core.common import digest, write
from PARK.replay_video import Track
from PARK.replays import BG, INK, LINE, MUTED, GoalOverlay, SurfaceView, label
from PARK.core.common import read

SIZE = (1272, 766)
FPS = 20
COLORS = ("#edba91", "#71debf")
COLUMNS = (24, 644)
EYE = np.array([-.70, -1., .23])
EYE /= np.linalg.norm(EYE)


class ContactPanel:
    def __init__(self, track, source, mini, color):
        self.track, self.color = track, color
        ticks, pads = np.nonzero(track.light)
        points = track.points[ticks, pads]
        _, first = np.unique(np.floor(points / .0045).astype(int), axis=0, return_index=True)
        first.sort()
        self.ticks, self.pixels = ticks[first], mini.pixels(points[first])
        self.cloud, self.shown = mini.reference.copy(), 0
        self.sums = np.cumsum(track.light.sum(axis=1)) - track.light[0].sum()
        self.overlays = GoalOverlay(source / "native", mini, read(source / "native/adapter.json"))
        self.meshes = {s: mini.image(trimesh.load_mesh(p, process=False), (115, 208, 182))
                       for s in track.f5 if (p := source/"score"/f"signed-{s}s.ply").is_file()}

    def show(self, canvas, x, tick):
        pen = ImageDraw.Draw(canvas)
        upto = np.searchsorted(self.ticks, tick, side="right")
        draw = ImageDraw.Draw(self.cloud)
        for u, v in self.pixels[self.shown:upto]:
            draw.ellipse((u-1, v-1, u+1, v+1), fill=self.color)
        self.shown = upto
        cloud = self.cloud.copy()
        self.overlays.draw(cloud, tick)
        canvas.paste(cloud, (x+7, 552))
        sec = tick // 100
        latest = max((s for s in self.meshes if s <= sec), default=None)
        if latest is not None:
            canvas.paste(self.meshes[latest], (x+298, 552))
            label(pen, (x+306, 703), f"F@5  {self.track.f5[latest]:.2%}   ·   {latest} s", 17)
        else:
            label(pen, (x+397, 623), "等待首次重建", 17, MUTED, anchor="mm")
        label(pen, (x+8, 703), f"有效指尖采样  {self.sums[tick]:,}", 17)
        label(pen, (x+603, 94), f"C25  {self.track.c25[sec]:.2%}     有效指尖  {self.track.light[tick].sum()} / 4",
              18, INK, anchor="rt")


def make_replay(folder):
    paths = (BASE, folder / "600s" / BASE.name)
    tracks = [Track(p/"score", OBJECT, SEED, SECONDS, "PARK") for p in paths]
    assert tracks[0].initial == tracks[1].initial
    assert tracks[0].model == tracks[1].model == digest(CASE/"model.mjb")
    ticks = np.r_[np.arange(0,21000,100), np.arange(21000,30000,25), np.arange(30000,60001,100)]
    truth = trimesh.load_mesh(CASE/"surface.obj", process=False)
    model = read_model(CASE/"model.mjb")
    with patch.object(film, "shared_direction", return_value=EYE):
        camera = film.FixedView(model, truth, tracks, sample_ticks=ticks)
    model.geom("bottle_visual").rgba[:] = (.82,.73,.55,.76)
    mini = SurfaceView(truth, camera.basis)
    panels = [ContactPanel(tr,p,mini,c) for tr,p,c in zip(tracks,paths,COLORS)]
    canvas = Image.new("RGB", SIZE, BG)
    pen = ImageDraw.Draw(canvas)
    label(pen,(24,16),"PARK  /  兔子耳部探索",32,INK,True)
    label(pen,(24,61),f"同一种子 {SEED}   ·   最长边 36.0 cm   ·   仿真实测轨迹",16,MUTED)
    for x, name, color in zip(COLUMNS, ("原设置", "复触微调"), COLORS):
        pen.line((x,83,x+603,83), fill=color, width=3)
        label(pen,(x,91),name,23,color,True)
        label(pen,(x+8,524),"累计触点与目标",19,INK,True)
        label(pen,(x+306,524),"当时的触觉重建",19,INK,True)
    pen.line((24,735,1248,735),fill=LINE)
    label(pen,(24,744),"蓝框为手腕，绿色为有效指尖接触。",15,MUTED)
    label(pen,(1248,744),"◇ 全局选区    ＋ 已下发目标",15,MUTED,anchor="rt")
    destination = folder/"exploration-comparison.mp4"
    with TemporaryDirectory(dir=folder) as temporary:
        partial = Path(temporary)/"replay.mp4"
        with (closing(mujoco.Renderer(model,height=390,width=604)) as renderer,
              imageio.get_writer(str(partial),format="FFMPEG",mode="I",fps=FPS,codec="libx264",
                                 quality=8,pixelformat="yuv420p",macro_block_size=1,
                                 output_params=["-movflags","+faststart","-threads","2"]) as writer):
            for t in ticks:
                frame = canvas.copy()
                pen = ImageDraw.Draw(frame)
                speed = 5 if 21000 <= t < 30000 else 20
                label(pen,(1248,21),f"{t/100:6.2f} / 600 仿真秒   ·   {speed}×",24,INK,True,"rt")
                for panel,x in zip(panels,COLUMNS):
                    frame.paste(camera.image(renderer,panel.track,t),(x,124))
                    panel.show(frame,x,t)
                writer.append_data(np.asarray(frame))
            for _ in range(FPS):
                writer.append_data(np.asarray(frame))
        frames = len(ticks)+FPS
        with imageio.get_reader(str(partial),format="FFMPEG") as video:
            assert video.count_frames() == frames and tuple(video.get_meta_data()["size"]) == SIZE
            for t in (0,24000,26000,60000):
                decoded = video.get_data(int(np.searchsorted(ticks,t)))
                if min(decoded[140:500,x:x+604].std() for x in COLUMNS) < 10:
                    raise ValueError(f"Missing replay data at {t}")
        partial.replace(destination)
    write(folder/"replay-checks.json",dict(fps=FPS,frames=frames,simulation_seconds=SECONDS,seed=SEED,
          slow_interval_s=[210,300],slow_speed=5,regular_speed=20,
          source_trace_sha256=[tr.sha for tr in tracks],sha256=digest(destination)))
    print(f"Verified {frames} frames at {destination}",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment",type=Path)
    make_replay(parser.parse_args().experiment.resolve())
