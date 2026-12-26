import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_timelens_bench.sh"


@unittest.skipUnless(shutil.which("bash"), "Bash is required for the evaluation launcher")
class EvaluationLauncherTest(unittest.TestCase):
    def run_workers(self, mode):
        # Stand in for the GPU workers and record exactly what reaches the scorer.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "evaluate.sh"
            script.write_bytes(SCRIPT.read_bytes().replace(b"\r\n", b"\n"))
            command = """
python() {
    if [[ $1 == evaluation/compute_metrics.py ]]; then
        cat "$3" > scored
        return
    fi
    shift
    while (( $# )); do
        case "$1" in
            --pred_path) prefix=$2 ;;
            --index) index=$2 ;;
        esac
        shift 2
    done
    mkdir -p "$(dirname "$prefix")"
    if [[ $index == 1 && $mode == fail ]]; then return 7; fi
    if [[ $index == 1 && $mode == missing ]]; then return 0; fi
    if [[ $index == 0 ]]; then echo stale > "${prefix}_old.jsonl"; fi
    echo "$index" > "${prefix}_${index}.jsonl"
}
if [[ $mode == no_gpu ]]; then
    unset CUDA_VISIBLE_DEVICES
    nvidia-smi() { :; }
fi
source ./evaluate.sh
"""
            result = subprocess.run(
                ["bash", "-c", command],
                cwd=root,
                env=dict(os.environ, datasets="sample", CUDA_VISIBLE_DEVICES="0,1,2", pred_path="results", mode=mode),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
            )
            scored = root / "scored"
            if mode == "success":
                self.assertEqual(len(list(root.rglob("*_old.jsonl"))), 1)
            else:
                self.assertFalse(list(root.rglob("sample.jsonl")))
            return result.returncode, scored.read_text().splitlines() if scored.exists() else None

    def test_failed_worker_prevents_partial_score(self):
        for mode in ("fail", "missing", "no_gpu"):
            with self.subTest(mode=mode):
                code, scores = self.run_workers(mode)
                self.assertNotEqual(code, 0)
                self.assertIsNone(scores)

    def test_all_workers_succeed(self):
        self.assertEqual(self.run_workers("success"), (0, ["0", "1", "2"]))
