"""Run a command for at most LIMIT seconds, then stop it with its children. kubectl starts a login helper that holds a lock for
every session of this computer: left hanging, it blocks them all (23 Dec 2026)."""
import os
import signal
import subprocess


def run(cmd, limit=60, cwd=None):
    """(return code, stdout, stderr); return code 124 after LIMIT seconds."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=cwd, start_new_session=True)
    try:
        out, err = p.communicate(timeout=limit)
        return p.returncode, out, err
    except subprocess.TimeoutExpired:
        for s in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, s)      # the group of this command only (start_new_session)
            except ProcessLookupError:
                break
            try:
                p.communicate(timeout=3)
                break
            except subprocess.TimeoutExpired:
                pass
        return 124, "", f"stopped after {limit} s: {' '.join(cmd[:6])}"
