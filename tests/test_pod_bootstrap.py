"""The one-command pod bootstrap, and the environments it builds.

MinerU cannot share an environment with vLLM 0.11 / torch 2.8, so the OCR server has its
own (the MinerU 4 pinned in configs/shared/ocr.yaml). The pipeline in the training
environment then refuses clearly, rather than with an ImportError, when documents still
need OCR.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "scripts" / "pod_bootstrap.sh"
SCRIPT = SCRIPT_PATH.read_text(encoding="utf-8")
BASH = shutil.which("bash")


# --------------------------------------------------------------------------
# The script
# --------------------------------------------------------------------------


def test_everything_it_builds_lives_on_the_volume():
    """The container disk is wiped on stop; the volume is not."""
    assert 'VENV="$WORKSPACE/venv"' in SCRIPT
    assert 'VENV_MINERU="${MINERU_VENV:-$WORKSPACE/venv-mineru4}"' in SCRIPT
    assert 'MODELS="$WORKSPACE/models"' in SCRIPT
    assert 'ensure_env HF_HOME "$WORKSPACE/.cache/huggingface"' in SCRIPT
    assert 'MINERU_CONFIG="$WORKSPACE/mineru.json"' in SCRIPT


def test_mineru_4_1_models_live_on_the_volume_where_the_server_reads_them():
    """MinerU 4.1+ defaults to ~/.mineru, the pod's own disk: a new pod failed every page (2026-12-10)."""
    assert 'export MINERU_MODEL_BASE_DIR="${MINERU_MODEL_BASE_DIR:-$WORKSPACE/mineru-models-$MINERU_VERSION}"' in SCRIPT
    server = (ROOT / "scripts" / "mineru_server.sh").read_text(encoding="utf-8")
    # The same folder, written into the 4.1 server's run.sh; the 4.0.x server keeps its own place.
    assert ('MODELS_LINE="export MINERU_MODEL_BASE_DIR=\\"${MINERU_MODEL_BASE_DIR:-/workspace/mineru-models-$VERSION}\\""'
            in server)
    assert 'MODELS_LINE=""' in server and "\n$MODELS_LINE\n" in server


def test_mineru_runs_on_the_gpu_on_its_pinned_weights_and_a_1x_config_path_is_replaced():
    assert 'ensure_env MINERU_DEVICE_MODE cuda' in SCRIPT
    assert 'ensure_env MINERU_MODEL_SOURCE local' in SCRIPT
    # A pod set up for MinerU 1.x has magic-pdf.json in .env: replaced like a template value.
    assert 'ensure_env MINERU_TOOLS_CONFIG_JSON "$MINERU_CONFIG" "$WORKSPACE/magic-pdf.json"' in SCRIPT


def test_the_ocr_server_and_training_get_separate_environments():
    assert 'make_venv "$VENV" train requirements-train.txt' in SCRIPT
    # The OCR server is the pinned MinerU (read from configs/shared/ocr.yaml, never copied
    # into the script), with the torch the training lock pins, in its own environment.
    assert '"$VENV_MINERU/bin/pip" install "mineru==$MINERU_VERSION"' in SCRIPT      # without the torch backend
    assert '"$VENV_MINERU/bin/pip" install "mineru[torch]==$MINERU_VERSION" "$TORCH_PIN"' in SCRIPT
    assert "configs/shared/ocr.yaml" in SCRIPT and "grep -m1 '^torch=='" in SCRIPT
    # The old in-process MinerU 3.4.5 environment is not built: training refuses its corpus.
    assert "venv-ocr" not in SCRIPT and "requirements-ocr.txt" not in SCRIPT


def test_a_rerun_installs_only_what_is_missing():
    """Each MinerU stage is skipped when its marker matches the pin."""
    assert '.fideon-mineru4' in SCRIPT
    assert 'models-$MINERU_VERSION-$MINERU_TIER-$MINERU_BACKEND' in SCRIPT
    assert 'is up to date (mineru' in SCRIPT and 'echo "models present"' in SCRIPT


def test_it_detaches_into_tmux_on_the_pod():
    assert "pod_run.sh start" in SCRIPT and "RUNPOD_POD_ID" in SCRIPT


def test_it_checks_the_gpu_the_mount_and_the_space_first():
    first_install = SCRIPT.index("make_venv \"$VENV\" train")
    for check in ("nvidia-smi", "mountpoint -q", "MIN_FREE_GB"):
        assert SCRIPT.index(check) < first_install, check
    assert 'MIN_FREE_GB="${FIDEON_MIN_FREE_GB:-150}"' in SCRIPT


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_gpu_check_survives_a_pod_with_several_gpus(tmp_path):
    """nvidia-smi writes one line per GPU. Cut short with `| head -n1`, it died
    of SIGPIPE on a 4x H200 pod and pipefail ended the bootstrap at step 1."""
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "nvidia-smi").write_text(
        '#!/usr/bin/env bash\nfor i in 0 1 2 3; do echo "NVIDIA H200, 143771 MiB"; sleep 0.05; done\n',
        encoding="utf-8", newline="\n")
    (fake / "nvidia-smi").chmod(0o755)
    start = SCRIPT.index('gpus="$(nvidia-smi')
    end = SCRIPT.index("\n", SCRIPT.index('echo "GPU:', start))
    check = "set -euo pipefail\n" + SCRIPT[start:end] + "\necho survived\n"
    done = subprocess.run([BASH, "-c", check], capture_output=True, text=True,
                          env={"PATH": f"{fake.as_posix()}:/usr/bin:/bin"})
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["GPU: NVIDIA H200, 143771 MiB x4", "survived"]


def test_the_base_model_comes_at_the_pinned_revision():
    assert "snapshot_download(repo_id=model_id, revision=revision" in SCRIPT
    assert '"PIN_ME"' in SCRIPT   # refuses to download a floating revision


def test_the_spike_runs_in_the_training_environment():
    assert re.search(r'"\$VENV/bin/python" scripts/phase0_spike.py --skip-mineru', SCRIPT)
    # The MinerU checks are the server's: scripts/mineru_server.sh check.
    assert "--only-mineru" not in SCRIPT and "mineru_server.sh check" in SCRIPT


def test_the_script_has_unix_line_endings():
    assert b"\r\n" not in SCRIPT_PATH.read_bytes()


# --------------------------------------------------------------------------
# .env: fill the pod's keys, never overwrite the operator's
# --------------------------------------------------------------------------


def _ensure_env_function() -> str:
    start = SCRIPT.index("ensure_env() {")
    return SCRIPT[start:SCRIPT.index("\n}\n", start) + 3]


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_ensure_env_fills_blanks_and_template_defaults_but_keeps_chosen_values(tmp_path):
    (tmp_path / ".env").write_text(
        "RUNPOD_VOLUME_MOUNT=/runpod-volume\nHF_HOME=\nMINERU_TOOLS_CONFIG_JSON=/mine.json\n",
        encoding="utf-8", newline="\n",
    )
    script = _ensure_env_function() + (
        "ensure_env RUNPOD_VOLUME_MOUNT /workspace /runpod-volume\n"
        "ensure_env HF_HOME /workspace/.cache/huggingface\n"
        "ensure_env MINERU_TOOLS_CONFIG_JSON /workspace/magic-pdf.json\n"
        "ensure_env NEW_KEY value\n"
    )
    subprocess.run([BASH, "-c", script], cwd=tmp_path, check=True, capture_output=True)
    env = (tmp_path / ".env").read_text(encoding="utf-8").splitlines()
    assert env == [
        "RUNPOD_VOLUME_MOUNT=/workspace",               # the template's default: replaced
        "HF_HOME=/workspace/.cache/huggingface",        # blank: filled
        "MINERU_TOOLS_CONFIG_JSON=/mine.json",          # chosen: kept
        "NEW_KEY=value",                                # missing: appended
    ]


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_templates_connection_string_survives_being_sourced(tmp_path):
    """pod_run.sh sources .env with bash. Unquoted, the value ends at its first ';'."""
    line = next(row for row in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
                if row.startswith("AZURE_STORAGE_CONNECTION_STRING="))
    (tmp_path / "env").write_text(line + "\n", encoding="utf-8", newline="\n")
    out = subprocess.run([BASH, "-c", 'set -a; . ./env; printf %s "$AZURE_STORAGE_CONNECTION_STRING"'],
                         cwd=tmp_path, check=True, capture_output=True, text=True).stdout
    assert out.endswith("AccountKey=..."), out


def test_an_unquoted_connection_string_is_refused():
    assert "contains ';' but is not quoted" in SCRIPT


def test_an_unquoted_sas_token_is_refused_and_either_login_will_do():
    """Sourced by bash, an unquoted token's '&' sends the rest to the background."""
    assert "contains '&' but is not quoted" in SCRIPT
    assert "for sas_key in AZURE_STORAGE_SAS_TOKEN AZURE_RAW_SAS_TOKEN; do" in SCRIPT
    assert "AZURE_STORAGE_ACCOUNT_URL + AZURE_STORAGE_SAS_TOKEN, or AZURE_STORAGE_CONNECTION_STRING" in SCRIPT


def _login_check(tmp_path: Path, env_text: str, **environ: str) -> subprocess.CompletedProcess:
    """Run the script's .env checks, from its quoting checks to its login check,
    against ``env_text`` as the pod's .env (and ``environ`` as the process's)."""
    start = SCRIPT.index("env_value() {")
    end = SCRIPT.index("\n# --- 3 and 4.", start)
    (tmp_path / ".env").write_text(env_text, encoding="utf-8", newline="\n")
    check = (
        "set -euo pipefail\n"
        'die() { echo "pod_bootstrap: $*" >&2; exit 1; }\n'
        'PENDING=(); REPO="$(pwd)"\n'
        + SCRIPT[start:end] + "\n"
        '[ ${#PENDING[@]} -eq 0 ] || printf "PENDING %s\\n" "${PENDING[@]}"\n'
        'printf "TOKEN=%s\\n" "${AZURE_STORAGE_SAS_TOKEN:-}"\n'
    )
    # Only PATH: a login in the test runner's own environment must not leak in.
    return subprocess.run([BASH, "-c", check], cwd=tmp_path, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", **environ})


_URL = "AZURE_STORAGE_ACCOUNT_URL=https://acct.blob.core.windows.net\n"
_CONN = 'AZURE_STORAGE_CONNECTION_STRING="DefaultEndpointsProtocol=https;AccountName=acct;AccountKey=fake"\n'


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("line, key", [
    ("export AZURE_STORAGE_SAS_TOKEN=sv=1&sig=fake\n", "AZURE_STORAGE_SAS_TOKEN"),
    ("   AZURE_STORAGE_SAS_TOKEN=sv=1&sig=fake\n", "AZURE_STORAGE_SAS_TOKEN"),
    ("AZURE_RAW_SAS_TOKEN=sv=1&sig=fake\n", "AZURE_RAW_SAS_TOKEN"),
    ("  export AZURE_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=https;AccountName=a;AccountKey=fake\n",
     "AZURE_STORAGE_CONNECTION_STRING"),
])
def test_an_unquoted_login_is_refused_however_the_line_is_written(tmp_path, line, key):
    """bash sources `export KEY=...` and an indented line as readily as a bare
    one. Matched only from the first column, those slipped past the check and
    the token was cut at its '&' - unset after sourcing."""
    done = _login_check(tmp_path, _URL + line)
    assert done.returncode == 1, done.stdout
    assert f"{key} in .env contains" in done.stderr and "but is not quoted" in done.stderr


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_quoted_exported_token_is_read_whole(tmp_path):
    done = _login_check(tmp_path, _URL + 'export AZURE_STORAGE_SAS_TOKEN="sv=1&sig=fake"\n')
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["TOKEN=sv=1&sig=fake"]


_MAIN = 'AZURE_STORAGE_SAS_TOKEN="sv=1&sig=main-fake"\n'


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("line, token", [
    # The value ends at the blanks; the comment, '&' and all, is not part of it.
    ("AZURE_RAW_SAS_TOKEN=   # empty: the account SAS serves raw & main\n", "sv=1&sig=main-fake"),
    ("AZURE_STORAGE_SAS_TOKEN=sv=1\\&sig=fake\n", "sv=1&sig=fake"),
    ('AZURE_STORAGE_SAS_TOKEN="sv=1&sig=fake"  # rotated by hand & monthly\n', "sv=1&sig=fake"),
    ('AZURE_STORAGE_SAS_TOKEN="sv=1&sig=fake"\r\n', "sv=1&sig=fake"),
])
def test_a_line_bash_reads_whole_is_not_refused(tmp_path, line, token):
    """The quoting check reads a value as bash reads it when sourcing .env: an
    unquoted ` # comment` after it is a comment, an '&' escaped with a backslash
    is an '&', and a CR is the line's end. Read as raw text, the first two were
    refused."""
    done = _login_check(tmp_path, _URL + _MAIN + line)
    assert done.returncode == 0, done.stderr
    # No PENDING: the commented raw token is empty, so no half raw login either.
    assert done.stdout.splitlines() == [f"TOKEN={token}"]


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("line", [
    "AZURE_STORAGE_SAS_TOKEN=sv=1&sig=fake  # a comment does not quote it\n",
    "AZURE_STORAGE_SAS_TOKEN=sv=1\\\\&sig=fake\n",      # an escaped backslash, then a bare '&'
])
def test_an_unquoted_ampersand_is_refused_beside_a_comment_or_an_escape(tmp_path, line):
    done = _login_check(tmp_path, _URL + line)
    assert done.returncode == 1, done.stdout
    assert "AZURE_STORAGE_SAS_TOKEN in .env contains '&' but is not quoted" in done.stderr


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_carriage_return_is_no_login(tmp_path):
    """Linux bash sources `AZURE_RAW_SAS_TOKEN=` from a .env saved on Windows as
    a lone CR. Python strips it to nothing (azure_from_environment), so it is no
    half SAS login there, and must not be one here."""
    done = _login_check(tmp_path, _CONN, AZURE_STORAGE_ACCOUNT_URL="\r", AZURE_RAW_SAS_TOKEN=" \r")
    assert done.returncode == 0, done.stderr
    assert "PENDING" not in done.stdout, done.stdout

    crlf = (_CONN + "AZURE_STORAGE_ACCOUNT_URL=\nAZURE_STORAGE_SAS_TOKEN=\nAZURE_RAW_SAS_TOKEN=\n")
    done = _login_check(tmp_path, crlf.replace("\n", "\r\n"))
    assert done.returncode == 0, done.stderr
    assert "PENDING" not in done.stdout, done.stdout


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("env_text", [
    _URL + "AZURE_STORAGE_SAS_TOKEN=\n" + _CONN,
    'AZURE_STORAGE_SAS_TOKEN="sv=1&sig=fake"\n' + _CONN,
    'AZURE_RAW_SAS_TOKEN="sv=1&sig=fake"\n' + _CONN,
])
def test_half_a_sas_login_is_reported_even_beside_a_connection_string(tmp_path, env_text):
    """Python refuses half a SAS login on every Blob call rather than falling
    back to the connection string, so the bootstrap must not call it done."""
    done = _login_check(tmp_path, env_text)
    assert done.returncode == 0, done.stderr
    assert any(line.startswith("PENDING ") and "half a SAS login" in line
               for line in done.stdout.splitlines()), done.stdout


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_raw_token_needs_a_separate_raw_container(tmp_path):
    login = _URL + 'AZURE_STORAGE_SAS_TOKEN="sv=1&sig=fake"\nAZURE_RAW_SAS_TOKEN="sv=1&sig=raw-fake"\n'
    done = _login_check(tmp_path, login)
    assert "AZURE_RAW_SAS_TOKEN is set" in done.stdout and "no separate raw container" in done.stdout

    done = _login_check(tmp_path, login + "AZURE_RAW_CONTAINER=insurance-extraction-raw\n")
    assert done.returncode == 0, done.stderr
    assert "PENDING" not in done.stdout


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_one_whole_login_is_enough_and_none_is_reported(tmp_path):
    assert "PENDING" not in _login_check(tmp_path, _CONN).stdout
    assert "PENDING" not in _login_check(tmp_path, _URL + 'AZURE_STORAGE_SAS_TOKEN="sv=1&sig=fake"\n').stdout
    missing = _login_check(tmp_path, "AZURE_STORAGE_ACCOUNT_URL=\n").stdout
    assert "PENDING set AZURE_STORAGE_ACCOUNT_URL + AZURE_STORAGE_SAS_TOKEN, or" in missing


# --------------------------------------------------------------------------
# The pipeline in the training environment, without MinerU
# --------------------------------------------------------------------------


def _ctx(pending):
    from types import SimpleNamespace

    return SimpleNamespace(raw=object(), tenant_id=None, doc_types=["policy"],
                           ocr_engine=None, pending=pending)


def test_pending_ocr_without_mineru_names_the_served_mineru(monkeypatch):
    """Review 2026-10-26 #4: the remedy reads through the served MinerU (the pin),
    never the OCR environment's in-process 3.4.5, whose corpus serving refuses."""
    from data_pipeline.ocr import run_mineru
    from orchestration import pipeline_dag

    monkeypatch.setattr("importlib.util.find_spec", lambda name, *a: None)
    monkeypatch.delenv("MINERU_URL", raising=False)
    monkeypatch.setattr(run_mineru, "find_unprocessed", lambda raw, dt, tenant, **held: ["d1", "d2"])
    with pytest.raises(pipeline_dag.PipelineError) as err:
        pipeline_dag.stage_preprocessing(_ctx(2))
    message = str(err.value)
    assert "policy: 2" in message
    assert "-m data_pipeline.ocr.run_mineru --doc-type policy --all-unprocessed --mineru-url" in message
    assert pipeline_dag.OCR_VENV not in message


def test_nothing_pending_needs_no_mineru(monkeypatch):
    from data_pipeline.ocr import run_mineru
    from orchestration import pipeline_dag

    monkeypatch.setattr("importlib.util.find_spec", lambda name, *a: None)
    monkeypatch.delenv("MINERU_URL", raising=False)                  # the in-process MinerU's path
    monkeypatch.setattr(run_mineru, "find_unprocessed", lambda raw, dt, tenant, **held: [])
    monkeypatch.setattr(run_mineru, "MinerUEngine", lambda: object())
    result = pipeline_dag.stage_preprocessing(_ctx(0))
    assert result.status == "completed"


# --------------------------------------------------------------------------
# The spike's OCR-environment mode
# --------------------------------------------------------------------------


def test_only_mineru_needs_a_pdf():
    from scripts import phase0_spike

    with pytest.raises(SystemExit):
        phase0_spike.main(["--only-mineru"])


def test_mineru_reads_on_the_gpu_not_the_cpu_reader():
    # auto quietly picks the CPU reader when a torch extra is missing; onnxruntime 1.31 is built for CUDA 13.
    assert 'ensure_env MINERU_MODEL_SMALL_BACKEND torch' in SCRIPT
    assert '"mineru[torch]==$MINERU_VERSION"' in SCRIPT
    assert 'ORT_GPU_PIN="${ORT_GPU_PIN:-1.22.0}"' in SCRIPT
    assert 'pip" uninstall -y onnxruntime onnxruntime-gpu' in SCRIPT
    assert 'install "onnxruntime-gpu==$ORT_GPU_PIN"' in SCRIPT


def test_the_ocr_server_refuses_to_start_without_a_gpu_and_forces_the_gpu_reader():
    server = (Path(__file__).resolve().parents[1] / "scripts" / "mineru_server.sh").read_text(encoding="utf-8")
    assert "GPU is not available for the OCR server" in server
    assert "export MINERU_MODEL_SMALL_BACKEND=torch" in server
    # a real model is loaded: the provider list names CUDA even when its library cannot load
    assert "onnxruntime.InferenceSession(" in server


def test_mineru_41_and_later_is_installed_and_run_as_its_docs_say():
    """Decision 2026-11-30: cycle 3 moves to MinerU 4.2.3 "standard". 4.1 changed how MinerU is installed, run
    and called; the pinned version picks the way, so 4.0.12 stays as it was until the pin moves."""
    assert 'sort -V | head -1)" = "4.1" ]; then MINERU_GEN=4.1' in SCRIPT
    assert 'VENV_MINERU="$WORKSPACE/venv-mineru-$MINERU_VERSION"' in SCRIPT
    assert '"$VENV_MINERU/bin/pip" install "mineru[full]==$MINERU_VERSION"' in SCRIPT
    assert 'mineru-kit" models download --tier "$MINERU_TIER" --small-backend torch --vlm-engine vllm' in SCRIPT
    assert 'mineru-kit" models verify --tier "$MINERU_TIER"' in SCRIPT
    server = (Path(__file__).resolve().parents[1] / "scripts" / "mineru_server.sh").read_text(encoding="utf-8")
    assert 'VENV="${MINERU_VENV:-/workspace/venv-mineru-$VERSION}"' in server
    assert 'mineru-kit\\" api-server --host 127.0.0.1 --port $port --tier $TIER --api-key' in server
    # start, stop and the port list find a server of either kind.
    assert "PROC='(mineru-api|mineru-kit api-server --host 127[.]0[.]0[.]1)'" in server
    assert server.count('pgrep -f "$PROC --port') >= 2 and 'pkill -f "$PROC --port $port"' in server


def test_the_server_generation_follows_the_pinned_version():
    import re
    import subprocess

    server = (Path(__file__).resolve().parents[1] / "scripts" / "mineru_server.sh").read_text(encoding="utf-8")
    rule = re.search(r'if \[ "\$\(printf .*?\n', server).group(0)
    for version, gen in (("4.0.12", "4.0"), ("4.1.0", "4.1"), ("4.2.3", "4.1"), ("10.0", "4.1")):
        snippet = f'VERSION={version}\n{rule}  echo 4.1\nelse\n  echo 4.0\nfi\n'
        out = subprocess.run(["bash", "-c", snippet], capture_output=True, text=True, check=True).stdout.strip()
        assert out == gen, (version, out)
