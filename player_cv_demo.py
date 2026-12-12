"""Replay a local video at capture speed. No device input or external service."""
import argparse
import contextlib
import json
import math
from pathlib import Path
import sys
import time

import cv2

from vision_module.standalone_role import StandaloneRoleTracker
from vision_module.standalone_role_assets import StandaloneRoleAssets


def main():
    parser = argparse.ArgumentParser(description="从本地录像逐帧读取角色位置，向标准输出写入 JSON Lines")
    parser.add_argument("video", type=Path)
    parser.add_argument("--state", type=Path, default=Path("demo-state"), help="独立的模板存放目录")
    parser.add_argument("--map-id", default=None)
    parser.add_argument("--fps", type=float, help="覆盖录像的播放帧率")
    parser.add_argument("--frames", type=int, help="最多处理的帧数")
    args = parser.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        cap.release()
        parser.error("无法打开录像，请检查路径与编解码器")
    tracker = StandaloneRoleTracker(StandaloneRoleAssets(args.state), logger=lambda msg: print(msg, file=sys.stderr))
    count = confirmed = 0
    try:
        fps = args.fps if args.fps is not None else cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            parser.error("帧率无效，请指定 --fps")
        due = time.monotonic()
        while args.frames is None or count < args.frames:
            ok, frame = cap.read()
            if not ok:
                break
            time.sleep(max(0., due - time.monotonic()))
            stamp = time.monotonic()
            due = max(due + 1. / fps, stamp)
            with contextlib.redirect_stdout(sys.stderr):
                r = tracker.update(frame, stamp, map_id=args.map_id, stream_epoch=1)
            observed = r.bbox is not None and r.feet is not None
            status = "observed" if observed else ("estimated" if r.predicted_feet is not None else "unknown")
            count += 1
            confirmed += int(observed)
            print(json.dumps(dict(frame=count, status=status, bbox=r.bbox, feet=r.feet,
                                  predicted_feet=r.predicted_feet, prediction_source=r.prediction_source,
                                  nameplate=r.nameplate_box, feature=r.feature_bbox,
                                  score=r.score, feature_score=r.feature_score, facing=r.facing,
                                  calibration=r.calibration_message), ensure_ascii=False,
                             default=lambda value: value.item()), flush=True)
    finally:
        tracker.close()
        cap.release()
    print(f"处理 {count} 帧，直接定位 {confirmed} 帧", file=sys.stderr)
    if not count:
        raise SystemExit("录像中没有可读画面")


if __name__ == "__main__":
    main()
