"""Soup, Sandwich, or Salad: local Flask server.

Run: python3 app.py            (opens browser at http://127.0.0.1:5317)
Flags: --model NAME  --port N  --no-browser
"""

import argparse
import threading
import time
import webbrowser

from flask import Flask, jsonify, render_template, request

from judge import Judge
from vectors import DEFAULT_MODEL, ModelManager

app = Flask(__name__)
manager = None
_judge = None
_judge_lock = threading.Lock()


def get_judge():
    global _judge
    if _judge is None:
        store = manager.store()
        if store is None:
            return None
        with _judge_lock:
            if _judge is None:
                _judge = Judge(store)
    return _judge


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    return jsonify(manager.status)


@app.route("/api/judge")
def judge_word():
    court = get_judge()
    if court is None:
        return jsonify({"error": {"code": "model_not_ready",
                                  "message": "The Institute is still deliberating.",
                                  "status": manager.status}}), 503
    food = request.args.get("food", "")
    if len(food) > 500:
        return jsonify({"error": {"code": "too_long",
                                  "message": "Brevity is enforced by the Institute."}}), 400
    t0 = time.perf_counter()
    try:
        result = court.judge(food)
    except ValueError as exc:
        code = str(exc)
        messages = {"empty_input": "The Institute requires a term.",
                    "too_long": "Brevity is enforced by the Institute."}
        return jsonify({"error": {"code": code,
                                  "message": messages.get(code, code)}}), 400
    if "error" in result:
        return jsonify(result), 422
    result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return jsonify(result)


def main():
    global manager
    parser = argparse.ArgumentParser(description="Soup, Sandwich, or Salad")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=5317)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    manager = ModelManager(args.model)
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    print(f"The Institute for Culinary Topology is deliberating at {url}")
    try:
        app.run(host="127.0.0.1", port=args.port, debug=False, use_reloader=False)
    except OSError as exc:
        raise SystemExit(
            f"Port {args.port} is busy ({exc}). Try: python3 app.py --port 5318")


if __name__ == "__main__":
    main()
