"""Loopback checks with the slot protocol peer; no GPU or model required."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import HTTPConnection
import json
import socket
import struct
import subprocess
import sys
import time

from q4_smoke import HOST, TEXT, completion, launch, request, smoke, wait_metric

cmd = [sys.argv[1], "--engine", sys.argv[2], "--model", "qwen4", "--port", "0"]
bad = subprocess.run(cmd + ["--host", "0.0.0.0"], capture_output=True, timeout=3)
assert bad.returncode == 1 and b"Usage" in bad.stderr

with launch(cmd) as port:
    pair = smoke(port)
    for entry in pair:
        job = entry["request"]
        result = entry["response"]
        assert result["choices"][0]["text"] == job["prompt"][0] * job["max_tokens"]
        assert result["usage"]["prompt_tokens"] == len(job["prompt"])
    overflow = request(port, TEXT, completion("x" * 4096, 1), 400)
    assert overflow["error"]["code"] == 400
    assert "context" in overflow["error"]["message"]
    for fields in (dict(prompt=""), dict(prompt="a\0b"), dict(stream=True),
                   dict(temperature=0.1), dict(stop=["Z"]), dict(top_p=1),
                   dict(max_tokens=2049), dict(prompt="x" * 60000)):
        assert "error" in request(port, TEXT, {"prompt": "a", **fields}, 400)
    request(port, TEXT, b'{"prompt":"a","prompt":"b"}', 400)
    request(port, "/v1/chat/completions", {"messages": []}, 400)
    request(port, TEXT, dict(prompt="x", model="wrong"), 404)
    assert request(port, TEXT, completion('"', 1))["choices"][0]["text"] == '"'

    # Cancel one owner mid-round and refill its slot while the peer runs.
    with ThreadPoolExecutor(1) as pool:
        peer = pool.submit(request, port, TEXT, completion("peer", 256))
        conn = HTTPConnection(HOST, port, timeout=5)
        try:
            conn.request("POST", TEXT, json.dumps(completion("abort", 512)))
            wait_metric(port, "q4_live_mask", minimum=3)
            conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        finally:
            conn.close()
        wait_metric(port, "q4_cancels_total", minimum=2)
        replacement = request(port, TEXT, completion("new", 3))
        assert replacement["choices"][0]["text"] == "nnn"
        assert not peer.done()
        assert peer.result()["choices"][0]["text"] == "p" * 256
    print("Qwen4 slot HTTP checks passed")


def submit(stack, port, prompt, limit):
    client = HTTPConnection(HOST, port, timeout=5)
    stack.callback(client.close)
    client.request("POST", TEXT, json.dumps(completion(prompt, limit)))
    return client


def check(client, prompt, limit):
    response = client.getresponse()
    result = json.loads(response.read())
    assert response.status == 200, result
    choice = result["choices"][0]
    assert choice["text"] == prompt[0] * limit and choice["finish_reason"] == "length"
    usage = result["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (len(prompt), limit)
    return result["id"]


def queue_deadline():
    timeout_ms = 200
    with launch(cmd + ["--queue-timeout-ms", str(timeout_ms)]) as port, ExitStack() as stack:
        jobs = [("A", 256), ("BB", 257)]
        peers = [submit(stack, port, *job) for job in jobs]
        before = wait_metric(port, "q4_live_mask", minimum=3)
        assert before["q4_live_mask"] == 3

        start = time.monotonic()
        queued = submit(stack, port, "queued", 1)
        response = queued.getresponse()
        elapsed = time.monotonic() - start
        assert elapsed >= timeout_ms / 1000, elapsed
        assert response.status == 503, response.status
        assert response.getheader("Retry-After") == "1"
        assert response.getheader("Connection") == "close"
        assert json.loads(response.read())["error"]["code"] == 503
        after = request(port, "/metrics")
        assert after["queue_timeouts_total"] == before["queue_timeouts_total"] + 1, after
        assert after["q4_live_mask"] == 3 and after["q4_cancels_total"] == 0, after

        ids = {check(client, *job) for client, job in zip(peers, jobs)}
        assert len(ids) == 2
        done = request(port, "/metrics")
        assert done["q4_live_mask"] == 0, done
        assert done["completion_tokens_total"] == sum(limit for _, limit in jobs), done
        assert request(port, TEXT, completion("queued", 1))["choices"][0]["text"] == "q"
        print(f"2 slots: queue deadline {elapsed:.3f}s, 503 + Retry-After, peers and retry passed")


queue_deadline()
