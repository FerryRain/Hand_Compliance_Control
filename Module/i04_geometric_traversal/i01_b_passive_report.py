"""Compare passive MCC and the two archived I01-B methods on the frozen wrist."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import trimesh

from .fingertip_benchmark import QUALITY, digest, read, read_contacts, score_case
from .fingertip_hand import DT
from .fingertip_r_gpis import voxel_representatives
from .fingertip_replay import chunks
from .fingertip_surface_report import MESH_SAMPLES, METRIC_SEED, render_summary
from .fingertip_traversal import surface_graph, write_json
from .i01_a_report import (MIN_ANGULAR_SPEED_RAD_S, MIN_LINEAR_SPEED_M_S, MOTION_WINDOW_S,
                           longest, moving_wrist_mask)


METHODS = {
    'fixed-passive-mcc': ('被动 MCC', 'Passive MCC', 'nominal_finger_planning'),
    'fixed-mcc': ('在线指端 IK＋MCC', 'Online fingertip IK + MCC', 'fixed_wrist_ik'),
    'fixed-dp': ('Finger Policy＋MCC', 'Finger Policy + MCC', 'inference_ms'),
}


def motion_metrics(case, palm, phase, moving):
    loads, position_errors = [], []
    offset = 0
    for trace in chunks(case):
        end = offset + len(trace['phase'])
        np.testing.assert_array_equal(trace['palm_command'], palm[offset:end])
        np.testing.assert_array_equal(trace['phase'], phase[offset:end])
        loads.append(trace['region_load_n'].max(axis=1))
        position_errors.append(np.linalg.norm(trace['qpos'][:, :3] - palm[offset:end, :3], axis=1))
        offset = end
    if offset != len(palm):
        raise ValueError(f'Incomplete wrist replay in {case.name}')

    load = np.concatenate(loads)
    with np.load(case / 'live_head_contacts.npz', allow_pickle=False) as contact:
        heads = np.zeros((len(palm), 4), dtype=bool)
        heads[contact['step'] - 1, contact['finger']] = True
    count = heads.sum(axis=1)
    three_light = moving & (count >= 3) & (load < 8.)
    edges = np.flatnonzero(np.diff(np.r_[False, three_light, False]))
    bouts = edges[1::2] - edges[::2]
    moving_steps = int(moving.sum())
    return dict(
        at_least_two=float((count[moving] >= 2).mean()),
        at_least_three=float((count[moving] >= 3).mean()),
        at_least_three_light=float(three_light.sum() / moving_steps),
        sustained_three_light=float(bouts[bouts * DT >= 1.].sum() / moving_steps),
        longest_three_light_s=longest(three_light),
        no_head_contact=float((count[moving] == 0).mean()),
        longest_no_head_contact_s=longest(moving & (count == 0)),
        contact_rate_by_finger=heads[moving].mean(axis=0).tolist(),
        peak_region_load_n=float(load.max()),
        over_40n_s=float((load > 40.).sum() * DT),
        wrist_position_error_p95_mm=float(1.e3 * np.percentile(np.concatenate(position_errors), 95)),
    )


def compare(root, archive, wrist):
    with np.load(wrist, allow_pickle=False) as tape:
        palm, phase = tape['palm_command'], tape['phase']
    moving = moving_wrist_mask(palm, phase == 'slide')
    if not moving.any():
        raise ValueError('The wrist tape contains no moving scan')
    wrist_sha = sha256(np.ascontiguousarray(palm, dtype="<f8").tobytes()).hexdigest()
    first = archive / 'fixed-mcc_r01'
    baseline = read(first / 'manifest.json')
    initial_sha = digest(first / 'initial.npz')
    graph = surface_graph()
    truth, _ = trimesh.sample.sample_surface(graph.mesh, MESH_SAMPLES, seed=METRIC_SEED + 1)
    rows, replay = [], []
    for watch in sorted(root.glob('fixed-passive-mcc_r??/stopwatch.json')):
        repeat = read(watch)['repeat']
        for branch, (_, _, timing_key) in METHODS.items():
            new = branch == 'fixed-passive-mcc'
            case = (root if new else archive) / f'{branch}_r{repeat:02d}'
            manifest = read(case / 'manifest.json')
            score = score_case(case, graph, truth) if new else read(case / 'score.json')
            timing = read(case / 'summary.json')['control_timing'][timing_key]
            for key in ('model_sha256', 'surface_sha256', 'mujoco', 'dt_s'):
                if manifest[key] != baseline[key]:
                    raise ValueError(f'{key} differs in {case.name}')
            if digest(case / 'initial.npz') != initial_sha:
                raise ValueError(f'Initial state differs in {case.name}')
            if manifest['controller']['parameters'] != baseline['controller']['parameters']:
                raise ValueError(f'MCC parameters differ in {case.name}')
            if score['states'] != len(palm) or score['wrist_sha256'] != wrist_sha or score['paced']:
                raise ValueError(f'Not a full offline run on the frozen tape in {case.name}')
            if new and (timing['calls'] or manifest['controller']['dp_inference'] or
                        manifest['planning_variables'] or manifest['planning']['mode'] != 'none'):
                raise ValueError(f'Active finger targets were enabled in {case.name}')

            rows.append(dict(branch=branch, repeat=repeat, source=str(case), archived=not new,
                             seed=score['seed'], quality=score['quality'],
                             passed_quality=score['passed_quality'], reconstruction=score['r_gpis_accuracy'],
                             seconds_to_written=score['seconds_to_written'],
                             reconstruction_s=score['reconstruction_s'], finger_target_compute=timing,
                             **motion_metrics(case, palm, phase, moving)))
            if repeat == 1:
                replay.append((case, score))
    if not rows:
        raise ValueError('No completed passive trials')

    result = dict(wrist_sha256=wrist_sha, phase_and_wrist_match_each_step=True,
                  initial_sha256=initial_sha, model_sha256=baseline['model_sha256'],
                  surface_sha256=baseline['surface_sha256'], mcc=baseline['controller']['parameters'],
                  steps=len(palm), simulated_s=len(palm) * DT, moving_slide_s=float(moving.sum() * DT),
                  motion_window_s=MOTION_WINDOW_S, linear_speed_threshold_m_s=MIN_LINEAR_SPEED_M_S,
                  angular_speed_threshold_rad_s=MIN_ANGULAR_SPEED_RAD_S, normal_force_threshold_n=.2,
                  low_region_load_n=8., sustained_bout_s=1., quality_gate=QUALITY, runs=rows)
    write_json(root / 'comparison.json', result)
    write_report(root, result)
    if replay:
        render_reconstruction(root, graph, truth, replay)


def render_reconstruction(root, graph, truth, replay):
    branches, meshes = [], []
    seconds = np.asarray(replay[0][1]['time_samples_s'])
    for case, score in replay:
        np.testing.assert_array_equal(seconds, score['time_samples_s'])
        points, _, _, _ = read_contacts(case)
        branches.append(dict(coverage=score['coverage'], voxels=points[voxel_representatives(points)],
                             reconstruction=dict(accuracy=score['r_gpis_accuracy'])))
        path = case / 'r_gpis.ply'
        meshes.append(trimesh.load_mesh(path, process=False) if path.is_file() else None)
    render_summary(root, seconds, branches, graph, meshes, truth,
                   case_labels=[label[1] for label in METHODS.values()])


def write_report(root, result):
    lines = [
        '# I01-B 同腕轨三组对照', '',
        f"三组共用 {result['simulated_s']:.3f} 秒、{result['steps']:,} 步的芥末瓶腕令。"
        '腕令由原腕指联合规划生成并冻结。逐步核对腕令和阶段，初态、物理模型及 MCC 参数一致。', '',
        '被动组以初始实测关节角作为固定名义目标，100 Hz MCC 用实际接触力修正电机目标。'
        '在线 IK 组按腕轨及触点求手指目标，Finger Policy 组调用同一冻结策略。'
        '两组参考结果来自 2026-11-20 的原 I01-B 记录。', '',
        f"接触率在共同腕令的运动扫描段计算，分母 {result['moving_slide_s']:.3f} 秒。"
        '指尖头部实测法向力达到 0.2 N 计接触，轻载要求四指与掌部五区均低于 8 N。'
        '持续轻载只累计连续至少 1 秒的三指或四指轻载接触。覆盖和重建使用整段路径的实际触点。', '',
        '## 两轮中位数', '',
        '| 方法 | ≥2 指 | ≥3 指 | 轻载 ≥3 指 | 连续 ≥1 s 的轻载 ≥3 指 | 零指接触 | 10 mm 覆盖 | 25 mm 覆盖 | F-score@5 mm |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    metric_keys = ('at_least_two', 'at_least_three', 'at_least_three_light',
                   'sustained_three_light', 'no_head_contact')
    timing_rows = []
    for branch, (label, _, _) in METHODS.items():
        cases = [run for run in result['runs'] if run['branch'] == branch]
        contact = [np.median([case[key] for case in cases]) for key in metric_keys]
        quality = [np.median([case['quality'][key] for case in cases]) for key in QUALITY]
        percentages = ' | '.join(f'{value:.2%}' for value in (*contact, *quality))
        lines.append(f'| {label} | {percentages} |')
        total = [case['seconds_to_written'] for case in cases]
        nominal = np.median([case['finger_target_compute'].get('total_s', 0.) for case in cases])
        peak = max(case['peak_region_load_n'] for case in cases)
        overload = np.median([case['over_40n_s'] for case in cases])
        passed = sum(case['passed_quality'] for case in cases)
        timing_rows.append(f'| {label} | {np.median(total):.2f} [{min(total):.2f}–{max(total):.2f}] | '
                           f'{nominal:.2f} | {peak:.1f} | {overload:.2f} | {passed}/{len(cases)} |')
    lines.extend([
        '', '## 耗时与载荷', '',
        '| 方法 | 到重建写完的墙钟秒（中位数 [范围]） | 每轮指端 IK 或策略推理累计秒 | 最大分区载荷 N | 超过 40 N 中位秒数 | 原质量门槛 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |', *timing_rows, '',
        '计时包含执行仿真和写完 R-GPIS。被动组与原两组在不同批次运行，墙钟耗时供对照。'
        '质量门槛沿用 10 mm ≥70%、25 mm ≥95%、F-score@5 mm ≥40%。', '',
        '[逐轮指标和腕轨校验](comparison.json) · [三组接触点与重建图](surface_results.png) · '
        '[同步对照回放](i01_b_same_wrist_three_way_8x.mp4)', '',
    ])
    (root / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--wrist', type=Path, required=True)
    args = parser.parse_args()
    compare(args.root, args.archive, args.wrist)


if __name__ == '__main__':
    main()
