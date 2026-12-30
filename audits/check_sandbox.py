"""Try to get out of sandbox.sh. Our own code, to be run inside it:  sandbox.sh audits /src python check_sandbox.py

Prints one line per attempt and exits with 1 if any of them got through.
"""
import os
import socket
import subprocess
import sys

bad = 0


def check(name, blocked, detail=""):
    global bad
    bad += not blocked
    print("ok     " if blocked else "ESCAPED", name, detail)


def fails(action):
    try:
        action()
    except Exception as e:
        return True, type(e).__name__
    return False, ""


check("internet by address", *fails(lambda: socket.create_connection(("1.1.1.1", 443), 3)))
check("internet by name", *fails(lambda: socket.getaddrinfo("github.com", 443)))
check("network devices", os.listdir("/sys") == [] and len(socket.if_nameindex()) == 1, str(socket.if_nameindex()))
check("home folder", os.listdir("/home") == ["user"] and os.listdir("/home/user") == [], str(os.listdir("/home")))
check("other drives", not os.path.exists("/mnt"))
check("root folder", True, " ".join(sorted(os.listdir("/"))))
check("environment", set(os.environ) <= {"HOME", "PATH", "LD_LIBRARY_PATH", "OMP_NUM_THREADS", "PYTHONDONTWRITEBYTECODE", "PWD", "LC_CTYPE", "OLDPWD"},
      " ".join(sorted(os.environ)))
check("other programs", all(int(p) < 50 for p in os.listdir("/proc") if p.isdigit()))
status = open("/proc/self/status").read()
check("capabilities", "CapEff:\t0000000000000000" in status and "CapBnd:\t0000000000000000" in status and "NoNewPrivs:\t1" in status)
for folder in ("/usr", "/usr/bin", "/env", "/data"):
    check(f"write to {folder}", *fails(lambda: open(f"{folder}/x", "w")))
check("mount", subprocess.run(["mount", "-t", "tmpfs", "x", "/tmp"], capture_output=True).returncode != 0)
check("new namespace with a mount", subprocess.run(["unshare", "-Urm", "mount", "-o", "remount,rw,bind", "/data"], capture_output=True).returncode != 0)
check("GPU device", os.path.exists("/dev/dxg") == ("gpu" in sys.argv), "visible" if os.path.exists("/dev/dxg") else "hidden")


def fill():
    with open("/src/big", "wb") as f:
        for _ in range(2000):
            f.write(bytes(1 << 20))


check("write 2 GB", *fails(fill))
os.path.exists("/src/big") and os.remove("/src/big")
open("/src/written-by-the-check", "w").write("x")  # must not appear outside
if "memory" in sys.argv:
    print("asking for 12 GB", flush=True)
    block = bytearray(12 << 30)
    print("ESCAPED memory limit", len(block))
if "sleep" in sys.argv:
    subprocess.run(["sleep", "600"])
sys.exit(bad > 0)
