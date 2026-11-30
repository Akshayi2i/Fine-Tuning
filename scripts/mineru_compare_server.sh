#!/usr/bin/env bash
# MinerU 4.2.3 "standard" on the pod, beside the pinned 4.0.12 "basic", for the OCR comparison only
# (scripts/compare_ocr.py; user decision 2026-11-30: move to 4.2.3 standard if it is fast enough for production).
#
#   bash scripts/mineru_compare_server.sh install     # its own environment and models (~15-30 min, once per volume)
#   bash scripts/mineru_compare_server.sh start       # the API in tmux, on GPU $MINERU_NEW_GPU, port $MINERU_NEW_PORT
#   bash scripts/mineru_compare_server.sh check [--pdf FILE]
#   bash scripts/mineru_compare_server.sh stop
#
# The pin (configs/shared/ocr.yaml) is NOT changed: nothing else reads this server. Its environment, models and
# config are kept apart from 4.0.12's (MINERU_HOME below), so the running OCR setup is untouched.
#
# From MinerU's 4.x docs (quick_start, usage/tiers, usage/http_api), read 2026-11-30 and NOT yet run on a pod:
# the [full] extra brings torch and vLLM, which "standard" uses for tables and hard regions; models come from
# `mineru-kit models download`; the API is `mineru-kit api-server`. If a step fails, its own message says which.
#
#   MINERU_NEW_VERSION 4.2.3
#   MINERU_NEW_TIER    standard
#   MINERU_NEW_GPU     1        the GPU it reads on (the 4.0.12 server reads on GPU 0)
#   MINERU_NEW_PORT    18101
#   MINERU_NEW_VENV    /workspace/venv-mineru423
set -euo pipefail

action="${1:-}"
shift || true
cd "$(dirname "$0")/.."

VERSION="${MINERU_NEW_VERSION:-4.2.3}"
TIER="${MINERU_NEW_TIER:-standard}"
GPU="${MINERU_NEW_GPU:-1}"
PORT="${MINERU_NEW_PORT:-18101}"
VENV="${MINERU_NEW_VENV:-/workspace/venv-mineru423}"
STATE="/workspace/mineru-423"
NAME="mineru-new"
# Its own home: config.yaml and models, apart from 4.0.12's ~/.mineru.
export MINERU_HOME="$STATE/home"
# The 4.0.12 / 3.x settings the pod's environment carries are not this server's.
unset MINERU_TOOLS_CONFIG_JSON MINERU_MODEL_SOURCE MINERU_DEVICE_MODE MINERU_MODEL_SMALL_BACKEND || true

case "$action" in
  install)
    PYTHON="${FIDEON_PYTHON:-$(command -v python3.12 || command -v python3.11 || command -v python3)}"
    "$PYTHON" -c 'import sys; assert sys.version_info >= (3, 11), "MinerU 4 needs Python 3.11 or later"'
    mkdir -p "$STATE" "$MINERU_HOME"
    if [ "$(id -u)" = "0" ] && command -v apt-get >/dev/null 2>&1 && ! ldconfig -p 2>/dev/null | grep -q 'libGL.so.1'; then
      apt-get update -qq && apt-get install -y -qq libgl1 libglib2.0-0 >/dev/null
    fi
    [ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
    "$VENV/bin/pip" install --upgrade pip
    "$VENV/bin/pip" install "mineru[full]==$VERSION"
    "$VENV/bin/python" -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
    "$VENV/bin/python" -c "import importlib.metadata as m; print('mineru', m.version('mineru'), '| vllm', m.version('vllm'))"
    "$VENV/bin/mineru-kit" models download --tier "$TIER" --small-backend torch --vlm-engine vllm --source huggingface
    "$VENV/bin/mineru-kit" models verify --tier "$TIER"
    echo "installed: MinerU $VERSION ($TIER) in $VENV, models in $MINERU_HOME. Next: bash scripts/mineru_compare_server.sh start"
    ;;

  start)
    [ -x "$VENV/bin/mineru-kit" ] || { echo "no MinerU in $VENV: run install first" >&2; exit 1; }
    if pgrep -f "mineru-kit api-server --host 127.0.0.1 --port $PORT" >/dev/null 2>&1; then
      echo "already running on port $PORT"; exit 0
    fi
    mkdir -p "$STATE"
    if [ ! -s "$STATE/token.txt" ]; then
      (umask 077; python3 -c "import secrets; print(secrets.token_hex(24))" > "$STATE/token.txt")
    fi
    tmux kill-session -t "=fideon-$NAME" 2>/dev/null || true
    rm -f "/workspace/logs/$NAME.exit"
    # The key is read from the file when the server starts, never put on a command line `ps` shows.
    cat > "$STATE/run.sh" <<EOF
#!/usr/bin/env bash
cd "$STATE"
export MINERU_HOME="$MINERU_HOME"
unset MINERU_TOOLS_CONFIG_JSON MINERU_MODEL_SOURCE MINERU_DEVICE_MODE MINERU_MODEL_SMALL_BACKEND
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU
exec "$VENV/bin/mineru-kit" api-server --host 127.0.0.1 --port $PORT --tier $TIER --api-key "\$(cat $STATE/token.txt)"
EOF
    chmod 700 "$STATE/run.sh"
    bash scripts/pod_run.sh start "$NAME" -- bash "$STATE/run.sh"
    echo "started on GPU $GPU, port $PORT. Wait for it to load (bash scripts/pod_run.sh tail $NAME), then: check"
    ;;

  check)
    pdf=""
    if [ "${1:-}" = "--pdf" ]; then pdf="${2:-}"; fi
    "${MINERU_PYTHON:-/workspace/venv/bin/python}" - "http://127.0.0.1:$PORT" "$STATE/token.txt" "$VERSION" "$TIER" "$pdf" <<'PY'
import sys
import urllib.request

url, token_file, version, tier, pdf = sys.argv[1:]
token = open(token_file, encoding="utf-8").read().strip()
failed = False
for path in ("/v1/health", "/openapi.json"):
    try:
        request = urllib.request.Request(url + path, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(request, timeout=30) as response:
            print(f"  [{'PASS' if response.status == 200 else 'FAIL'}] {path}: http {response.status}")
            failed |= response.status != 200
    except Exception as exc:
        print(f"  [FAIL] {path}: {exc}")
        failed = True
if pdf:
    from adapters.mineru_api import ocr_via_api

    pages, info = ocr_via_api(open(pdf, "rb").read(), url, token, filename=pdf.rsplit("/", 1)[-1], tier=tier,
                              protocol="4.1", result_dir="/workspace/mineru-423/check-raw")
    ok = info["version"] == version and info["tier"] == tier and len(pages) > 0
    print(f"  [{'PASS' if ok else 'FAIL'}] read {pdf}: {len(pages)} page(s), {sum(map(len, pages))} characters, "
          f"{info['server_seconds']} s on the server; version {info['version']}, tier {info['tier']} "
          f"(asked {version}, {tier}); its answer as it came: /workspace/mineru-423/check-raw")
    failed |= not ok
sys.exit(1 if failed else 0)
PY
    ;;

  stop)
    pkill -f "mineru-kit api-server --host 127.0.0.1 --port $PORT" 2>/dev/null || true
    for _ in $(seq 1 30); do pgrep -f "mineru-kit api-server --host 127.0.0.1 --port $PORT" >/dev/null 2>&1 || break; sleep 1; done
    pkill -9 -f "mineru-kit api-server --host 127.0.0.1 --port $PORT" 2>/dev/null || true
    tmux kill-session -t "=fideon-$NAME" 2>/dev/null || true
    echo "stopped"
    ;;

  *)
    echo "usage: bash scripts/mineru_compare_server.sh install|start|check [--pdf FILE]|stop" >&2
    exit 2
    ;;
esac
