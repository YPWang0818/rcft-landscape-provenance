"""The driver of the full verification run (scripts/exotic-full-run.sh, scripts/exotic-run-one.sh) with a stub interpreter:
entries are independent (a failure stops nothing else and is retried), `after` and `all` wait for the entries they need, a busy
entry (exit status 75) costs no attempt, an entry can be run by itself, and procs=N starts N processes."""
import os
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUB = r"""#!/usr/bin/env bash
cand="$3"; stage=all
while [ $# -gt 0 ]; do [ "$1" = --stages ] && stage="$2"; shift; done
d="$STUB_DIR"; f="$d/$cand.$stage.count"
exec 8>"$f.lock"; flock 8
n=$(cat "$f" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$f"
flock -u 8
echo "stub $cand $stage run $n"
if [ "$cand" = 3 ]; then                    # records the limits (ulimit -v, GiB) of the processes running at a time
  g=$(( $(ulimit -v) / 1048576 )); exec 7>"$d/load.lock"
  flock 7; l=$(( $(cat "$d/load" 2>/dev/null || echo 0) + g )); echo $l > "$d/load"
  [ $l -gt "$(cat "$d/peak" 2>/dev/null || echo 0)" ] && echo $l > "$d/peak"; flock -u 7
  sleep 1
  flock 7; echo $(( $(cat "$d/load") - g )) > "$d/load"; flock -u 7
fi
case "$cand.$stage" in
  1.fail) exit 1 ;;
  1.flaky) [ $n -ge 2 ] && exit 0; exit 1 ;;
  2.busy) [ $n -ge 2 ] && exit 0; exit 75 ;;
  1.shared) sleep 1; exit 0 ;;
  *) exit 0 ;;
esac
"""
QUEUE = "1 a\n1 b after=a\n1 fail\n1 c after=fail\n1 flaky mem=7\n1 shared procs=3\n1 all\n2 busy\n2 x after=busy\n2 all\n"


@pytest.fixture
def stub(tmp_path):
    py = tmp_path / "py"
    py.write_text(STUB)
    py.chmod(0o755)
    (tmp_path / "queue").write_text(QUEUE)
    env = dict(os.environ, STUB_DIR=str(tmp_path), EXOTIC_BUSY_WAIT="1")
    return tmp_path, env


def _count(d, name):
    f = d / f"{name}.count"
    return int(f.read_text()) if f.exists() else 0


def test_driver_entries_are_independent(stub):
    d, env = stub
    cmd = [os.path.join(ROOT, "scripts", "exotic-full-run.sh"), "--queue", str(d / "queue"), "--state", str(d / "state"),
           "--python", str(d / "py"), "--jobs", "4", "--attempts", "2"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    st = set(os.listdir(d / "state" / "status"))
    assert {"1_a.done", "1_b.done", "1_flaky.done", "1_shared.done", "2_busy.done", "2_x.done", "2_all.done"} <= st
    assert "1_fail.failed" in st and "1_fail.done" not in st and "1_c.done" not in st and "1_all.done" not in st
    assert not [f for f in st if ".running." in f or f.endswith(".busy")]
    assert (d / "state" / "status" / "1_fail.attempts").read_text().strip() == "2" and _count(d, "1.fail") == 2
    assert _count(d, "1.flaky") == 2 and _count(d, "1.c") == 0 and _count(d, "1.all") == 0       # retried; never started
    assert _count(d, "2.busy") == 2 and "2_busy.attempts" not in st                             # busy: no attempt counted
    assert _count(d, "1.shared") == 3 and len([f for f in os.listdir(d / "state") if f.startswith("1_shared.p")]) == 3
    assert "ulimit -v 7 GiB" in (d / "state" / "1_flaky.log").read_text()
    assert "open: 1_fail" in r.stdout and "7 of 10 entries done" in r.stdout
    # a second invocation starts nothing that is done, and the entry out of attempts stays
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and _count(d, "1.a") == 1 and _count(d, "1.fail") == 2 and "start" not in r.stdout.split("jobs", 1)[1]
    # --only restricts the queue; the dry run lists the states
    r = subprocess.run(cmd + ["--only", "2", "--dry-run"], env=env, capture_output=True, text=True, timeout=60)
    assert "2_busy" in r.stdout and "1_a" not in r.stdout and "[done]" in r.stdout


def test_run_one_by_itself(stub):
    d, env = stub
    one = [os.path.join(ROOT, "scripts", "exotic-run-one.sh")]
    opts = ["--state", str(d / "state"), "--python", str(d / "py"), "--mem-gb", "5"]
    assert subprocess.run(one + ["1", "fail"] + opts, env=env, timeout=60).returncode == 1
    assert subprocess.run(one + ["2", "busy"] + opts, env=env, timeout=60).returncode == 75
    assert subprocess.run(one + ["1", "a"] + opts, env=env, timeout=60).returncode == 0
    st = set(os.listdir(d / "state" / "status"))
    assert st == {"1_fail.failed", "1_a.done"}                                                # busy records nothing
    assert subprocess.run(one + ["1", "a,b"] + opts, env=env, capture_output=True, timeout=60).returncode == 2
    assert "ulimit -v 5 GiB" in (d / "state" / "1_a.log").read_text()


def test_total_memory(stub):
    """--total-mem-gb: the limits of the processes running at a time fit the total; an entry above it runs alone under the
    total; without the option the same queue runs side by side."""
    d, env = stub
    (d / "queue").write_text("3 a mem=6\n3 b mem=6\n3 par procs=3 mem=4\n3 huge mem=50\n3 c mem=2\n3 all mem=3\n")
    cmd = [os.path.join(ROOT, "scripts", "exotic-full-run.sh"), "--queue", str(d / "queue"), "--python", str(d / "py"),
           "--jobs", "8"]
    r = subprocess.run(cmd + ["--state", str(d / "state"), "--total-mem-gb", "10"], env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0 and "6 of 6 entries done" in r.stdout, r.stdout + r.stderr
    assert 6 < int((d / "peak").read_text()) <= 10 and int((d / "load").read_text()) == 0
    assert "ulimit -v 10 GiB" in (d / "state" / "3_huge.log").read_text() and 1 <= _count(d, "3.par") <= 3
    (d / "peak").unlink()
    r = subprocess.run(cmd + ["--state", str(d / "state2")], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and int((d / "peak").read_text()) > 10
