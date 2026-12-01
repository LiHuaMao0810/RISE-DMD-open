"""Private, lossless OCR IPC between independent PyTorch/Paddle environments."""
from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

import numpy as np

MAX_PAYLOAD = 64 * 1024 * 1024


def canonical_gpu_uuid(value):
    # PyTorch exposes the bare UUID; CUDA_VISIBLE_DEVICES requires GPU-UUID.
    text = str(value)
    if text.startswith("GPU-"):
        text = text[4:]
    return "GPU-" + str(uuid.UUID(text))


def isolated_interpreter(value):
    # Resolving bin/python's symlink would discard the venv and run system Python.
    interpreter = Path(value).expanduser().absolute()
    configuration = interpreter.parent.parent / "pyvenv.cfg"
    if not interpreter.is_file() or not configuration.is_file():
        raise ValueError("OCR worker requires an explicit isolated venv interpreter")
    if "include-system-site-packages = false" not in configuration.read_text().lower():
        raise ValueError("OCR worker venv must not inherit system packages")
    return interpreter


def recv_exact(stream, count):
    data = bytearray()
    while len(data) < count:
        part = stream.recv(count - len(data))
        if not part:
            raise EOFError("OCR IPC peer disconnected")
        data.extend(part)
    return bytes(data)


def send_packet(stream, header, payload=b""):
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("OCR payload exceeds limit")
    encoded = json.dumps({**header, "payload_size": len(payload)}, allow_nan=False).encode()
    if len(encoded) > 1024 * 1024:
        raise ValueError("OCR header exceeds limit")
    stream.sendall(struct.pack("!I", len(encoded)) + encoded + payload)


def recv_packet(stream):
    size, = struct.unpack("!I", recv_exact(stream, 4))
    if not 0 < size <= 1024 * 1024:
        raise ValueError("invalid OCR header length")
    header = json.loads(recv_exact(stream, size))
    payload_size = header.get("payload_size")
    if not isinstance(payload_size, int) or not 0 <= payload_size <= MAX_PAYLOAD:
        raise ValueError("invalid OCR payload length")
    return header, recv_exact(stream, payload_size)


def request_arrays(header, payload):
    shape = header.get("shape", [])
    if (len(shape) != 4 or any(not isinstance(n, int) or n <= 0 for n in shape)
            or shape[-1] != 3 or math.prod(shape) != len(payload)
            or len(header.get("prompts", [])) != shape[0]):
        raise ValueError("invalid RGB image/prompt batch")
    if hashlib.sha256(payload).hexdigest() != header.get("pixels_sha256"):
        raise ValueError("OCR request pixel hash mismatch")
    return np.frombuffer(payload, dtype=np.uint8).reshape(shape)


def validate_response(response, request_id, count, pixels_sha256):
    if response.get("request_id") != request_id:
        raise RuntimeError("OCR response request order mismatch")
    if response.get("error"):
        raise RuntimeError("OCR worker failed: " + response["error"])
    scores = response.get("scores", [])
    if response.get("pixels_sha256") != pixels_sha256 or len(scores) != count:
        raise RuntimeError("OCR response image identity/count mismatch")
    if any(not isinstance(s, (float, int)) or not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise RuntimeError("OCR worker returned invalid scores")
    return scores


class OcrWorkerClient:
    def __init__(self, device):
        import torch

        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("isolated OCR training backend requires CUDA")
        self.expected_uuid = canonical_gpu_uuid(torch.cuda.get_device_properties(device).uuid)
        interpreter = isolated_interpreter(os.environ["RISE_OCR_WORKER_PYTHON"])
        self.directory = Path(tempfile.mkdtemp(prefix=f"rdocr-{os.getuid()}-"))
        assert self.directory.stat().st_uid == os.getuid()
        self.stream = None
        self.process = None
        self.request_id = 0
        self.closed = False
        self.log = None
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        record = Path(os.environ["RISE_OCR_WORKER_RECORD_DIR"]).resolve(strict=True)
        if record.stat().st_uid != os.getuid():
            raise ValueError("OCR record directory must be personally owned")
        self.record = record / f"worker-parent-{os.getpid()}-rank-{rank}.json"
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("RISE_OCR_WORKER_PYTHON", None)  # The worker always uses local OCR.
        env.update(PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES=self.expected_uuid,
                   RISE_OCR_DEVICE="cuda:0", RISE_STRICT_SCORING="1",
                   FLAGS_allocator_strategy="auto_growth", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env["RISE_SCORING_AUDIT_DIR"] = str(record / f"raw-parent-{os.getpid()}-rank-{rank}")
        path = self.directory / "s"
        self.log = self.record.with_suffix(".log").open("w")
        command = [str(interpreter), "-u", str(Path(__file__).resolve()), str(path), str(os.getpid())]
        self.process = subprocess.Popen(command, env=env, stdout=self.log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        self.record.write_text(json.dumps({"parent_pid": os.getpid(), "pid": self.process.pid,
            "process_group": self.process.pid, "rank": rank, "gpu_uuid": self.expected_uuid,
            "start_ticks": Path(f"/proc/{self.process.pid}/stat").read_text().split()[21],
            "command": command, "status": "starting"}, indent=2))
        atexit.register(self.close)
        try:
            deadline = time.monotonic() + 300
            while not path.exists():
                if self.process.poll() is not None:
                    raise RuntimeError(f"OCR worker exited; see {self.log.name}")
                if time.monotonic() > deadline:
                    raise TimeoutError("OCR worker startup timed out")
                time.sleep(.1)
            self.stream = socket.socket(socket.AF_UNIX)
            self.stream.settimeout(300)
            self.stream.connect(str(path))
            ready, _ = recv_packet(self.stream)
            if ready.get("error"):
                raise RuntimeError(ready["error"])
            if ready.get("gpu_uuid") != self.expected_uuid or ready.get("kind") != "ready":
                raise RuntimeError("OCR worker GPU identity mismatch")
            if Path(ready["prefix"]).resolve() != interpreter.parent.parent.resolve():
                raise RuntimeError("OCR worker did not use its configured isolated environment")
            d = json.loads(self.record.read_text())
            self.record.write_text(json.dumps({**d, "status": "ready", "worker": ready}, indent=2))
            self.stream.settimeout(120)
        except BaseException:
            try:
                self.close()
            except Exception:
                pass  # Cleanup must not replace the original worker failure.
            raise

    def __call__(self, images, prompts):
        images = images if isinstance(images, np.ndarray) else np.stack([np.asarray(im) for im in images])
        if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("OCR IPC requires RGB uint8 batches")
        images = np.ascontiguousarray(images)
        payload = images.tobytes()
        self.request_id += 1
        digest = hashlib.sha256(payload).hexdigest()
        send_packet(self.stream, {"request_id": self.request_id, "shape": list(images.shape),
                    "prompts": list(prompts), "pixels_sha256": digest}, payload)
        response, _ = recv_packet(self.stream)
        return validate_response(response, self.request_id, len(images), digest)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.stream is not None:
            self.stream.close()
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=10)
            if self.record.exists():
                d = json.loads(self.record.read_text())
                self.record.write_text(json.dumps({**d, "status": "closed", "exit_code": self.process.returncode}, indent=2))
        if self.log is not None:
            self.log.close()
        path = self.directory / "s"
        path.unlink(missing_ok=True)
        self.directory.rmdir()


def serve(path, parent_pid):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rise_dmd.rewards.ocr import OcrScorer
    import importlib.metadata as metadata

    scorer = OcrScorer("cuda:0")
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(path)
    os.chmod(path, 0o600)
    listener.listen(1)
    listener.settimeout(1)
    try:
        while Path(f"/proc/{parent_pid}").exists():
            try:
                connection, _ = listener.accept()
                break
            except socket.timeout:
                continue
        else:
            return
        with connection:
            connection.settimeout(120)
            try:
                scorer._get_ocr()
                versions = {}
                for package in ("torch", "paddlepaddle-gpu", "paddleocr"):
                    try:
                        versions[package] = metadata.version(package)
                    except metadata.PackageNotFoundError:
                        versions[package] = None
                send_packet(connection, {"kind": "ready", "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"],
                    "python": sys.executable, "prefix": sys.prefix, "versions": versions})
                while Path(f"/proc/{parent_pid}").exists():
                    if not select.select([connection], [], [], 1)[0]:
                        continue
                    header, payload = recv_packet(connection)
                    images = request_arrays(header, payload)
                    started = time.perf_counter()
                    scores = scorer(list(images), header["prompts"])
                    send_packet(connection, {"request_id": header["request_id"], "scores": scores,
                        "pixels_sha256": header["pixels_sha256"], "seconds": time.perf_counter() - started})
            except EOFError:
                pass
            except BaseException:
                error = traceback.format_exc()
                try:
                    send_packet(connection, {"request_id": locals().get("header", {}).get("request_id"), "error": error})
                finally:
                    raise
    finally:
        listener.close()


if __name__ == "__main__":
    serve(sys.argv[1], int(sys.argv[2]))
