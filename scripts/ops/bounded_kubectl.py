"""bk.py <seconds> <kubectl arguments>: kubectl that is stopped with its login helper after that time. The output passes through
unchanged, binary data included."""
import os, signal, subprocess, sys
p = subprocess.Popen(["kubectl", *sys.argv[2:]], start_new_session=True)
try:
    sys.exit(p.wait(timeout=int(sys.argv[1])))
except subprocess.TimeoutExpired:
    for s in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(p.pid, s)      # the group of this command only
            p.wait(timeout=3)
            break
        except subprocess.TimeoutExpired:
            pass
        except ProcessLookupError:
            break
    sys.exit(124)
