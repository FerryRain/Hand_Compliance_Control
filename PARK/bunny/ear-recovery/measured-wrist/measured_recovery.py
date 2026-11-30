"""Rebase an out-of-range recovery template on the observed wrist orientation."""
from dataclasses import replace
from pathlib import Path
import sys

from PARK.measured_start import MeasuredStartWorker


class MeasuredRecoveryFrame:
    def __init__(self, guide):
        self.guide = guide
        self.native_update = guide.update

    def __call__(self, surface, tick, pads, ids, normal, wrist_rotation):
        packet = self.guide.recovery_input
        if packet is None or packet.station is None or self.guide.active_target is not None:
            return self.native_update(surface, tick, pads, ids, normal, wrist_rotation)
        measured = self.guide.state["wrist_rotation"]
        angle = (packet.station.attitude * measured.inv()).magnitude()
        # mesh_target accepts at most 1.12 rad from the live wrist. Keep its six
        # patch nominations, measured contact sites, normals and acceptance tests.
        if angle <= 1.12:
            return self.native_update(surface, tick, pads, ids, normal, wrist_rotation)
        self.guide.recovery_input = replace(packet, station=replace(packet.station, attitude=measured))
        try:
            event = self.native_update(surface, tick, pads, ids, normal, wrist_rotation)
        finally:
            self.guide.recovery_input = packet
        audit = (event or {}).get("mesh_recontact_query")
        if audit is not None:
            audit.update(measured_frame_tick=tick, template_angle_rad=float(angle))
        return event


class MeasuredRecoveryWorker(MeasuredStartWorker):
    def __init__(self, servo, paced):
        super().__init__(servo, paced)
        servo.selector.guide.update = MeasuredRecoveryFrame(servo.selector.guide)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    sys.path.insert(1, str(here.parent))
    from evaluate_recovery import BASE, evaluate
    evaluate(Path(__file__).resolve(), MeasuredRecoveryWorker, here / "600s" / BASE.name,
             "bunny_measured_recovery_frame")
