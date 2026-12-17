"""Smoke-test script for running service (local, Docker, rollback, CI)."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def _request(method: str, url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def wait_until_ready(base_url: str, timeout_sec: float = 20.0) -> dict:
    deadline = time.time() + timeout_sec
    last_err = None
    while time.time() < deadline:
        try:
            code, body = _request("GET", f"{base_url}/health")
            if code == 200 and body.get("status") == "ok":
                return body
        except Exception as exc:
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(f"Service did not become healthy within {timeout_sec}s: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run smoke-test against helpdesk API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--expected-release", default=None)
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    health = wait_until_ready(base)
    print("HEALTH:", json.dumps(health, ensure_ascii=False))

    code_v, version = _request("GET", f"{base}/version")
    assert code_v == 200, f"Expected 200 from /version, got {code_v}"
    print("VERSION:", json.dumps(version, ensure_ascii=False))
    if args.expected_release:
        actual = version.get("release_id")
        assert actual == args.expected_release, f"Expected release_id={args.expected_release}, got {actual}"

    code_ok, pred_ok = _request(
        "POST",
        f"{base}/predict",
        {"text": "Не могу зайти в LMS, система просит сбросить пароль"},
    )
    assert code_ok == 200, f"Expected 200 from /predict, got {code_ok}: {pred_ok}"
    assert pred_ok["category"] == "it_access", f"Unexpected category: {pred_ok}"
    assert pred_ok.get("request_id"), "Missing request_id"
    assert pred_ok.get("model_version"), "Missing model_version"
    print("PREDICT_OK:", json.dumps(pred_ok, ensure_ascii=False))

    code_bad, pred_bad = _request("POST", f"{base}/predict", {"text": "   "})
    assert code_bad == 422, f"Expected 422 for empty input, got {code_bad}: {pred_bad}"
    print("PREDICT_INVALID:", json.dumps(pred_bad, ensure_ascii=False))

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"SMOKE TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
