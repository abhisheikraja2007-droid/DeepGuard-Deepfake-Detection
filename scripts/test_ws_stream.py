import argparse
import asyncio
import json
import time
import uuid

import cv2
import websockets


async def simulate_extension_stream(
    video_path: str = "Ai.mp4",
    realtime: bool = True,
    max_frames: int = 60,
    ws_url: str = "ws://localhost:8000/ws/stream",
) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(src_fps / 15.0)))
    post_id = str(uuid.uuid4()).encode("utf-8")
    responses = []

    async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
        async def receiver():
            try:
                async for msg in ws:
                    data = json.loads(msg)
                    responses.append(data)
                    print(f"[RECV] {data}", flush=True)
            except websockets.ConnectionClosed:
                pass

        recv_task = asyncio.create_task(receiver())
        t_start = time.perf_counter()
        decoded, sent = 0, 0
        try:
            while sent < max_frames:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                decoded += 1
                if (decoded - 1) % stride != 0:
                    continue

                h, w = frame.shape[:2]
                scale = 640.0 / max(h, w)
                if scale < 1.0:
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    continue
                packet = post_id + bytes([1]) + buf.tobytes()
                await ws.send(packet)
                sent += 1

                if realtime:
                    target_t = t_start + sent * (1.0 / 15.0)
                    delay = target_t - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)

            await asyncio.sleep(1.5)
        finally:
            cap.release()
            await ws.close()
            await recv_task

    elapsed = time.perf_counter() - t_start
    vis_cnt = sum(1 for r in responses if r.get("stage") == "visual")
    rppg_cnt = sum(1 for r in responses if r.get("stage") == "rppg_verified")
    print(f"Summary: sent={sent}, elapsed={elapsed:.2f}s, visual={vis_cnt}, rppg_verified={rppg_cnt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="Ai.mp4")
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--no-realtime", action="store_true")
    args = parser.parse_args()
    asyncio.run(simulate_extension_stream(args.video, realtime=not args.no_realtime, max_frames=args.max_frames))
