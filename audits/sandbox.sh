#!/bin/bash
# Run a command inside a throwaway root: no network, no home folder, no other drives, no saved logins.
#   sandbox.sh SRC WORKDIR COMMAND...
# SRC is copied into memory as /src, so nothing the command writes reaches the disk. Settings come from variables:
#   AUDIT_ENV      a Python environment, seen as /env (read only)
#   AUDIT_DATA     a folder of prepared data sets, seen as /data (read only)
#   AUDIT_GPU=1    show the GPU device (gpu.sh sets this)
#   AUDIT_SECONDS  time limit, default 900. Memory (8 GB), written files (1.5 GB, in memory) and tasks are limited too.
set -eu
src=$(realpath "$1"); work=$2; shift 2
root=$(mktemp -d /tmp/sandbox-XXXXXX); trap 'rmdir "$root"' EXIT
export src work root AUDIT_ENV AUDIT_DATA AUDIT_GPU=${AUDIT_GPU:-}
systemd-run --user --scope --quiet --collect -p MemoryMax=8G -p MemorySwapMax=0 -p TasksMax=512 -p RuntimeMaxSec="${AUDIT_SECONDS:-900}" \
unshare --user --map-root-user --mount --net --pid --fork --kill-child --ipc bash -c '
  set -eu
  mount -t tmpfs -o size=1500m tmpfs "$root"; cd "$root"
  mkdir -p src env data dev proc tmp home/user usr etc sys
  cp -r "$src"/. src/
  mount --rbind /usr usr; mount -o remount,ro,bind usr
  mount --bind "$AUDIT_ENV" env; mount -o remount,ro,bind env
  mount --bind "$AUDIT_DATA" data; mount -o remount,ro,bind data
  for l in bin lib lib64 sbin; do ln -s usr/$l $l; done
  cp /etc/ld.so.cache /etc/passwd /etc/group etc/ 2>/dev/null || true
  for d in null zero random urandom ${AUDIT_GPU:+dxg}; do touch dev/$d; mount --bind /dev/$d dev/$d; done
  mkdir -p dev/shm workspace; ln -s /data workspace/data   # one audited loop reads /workspace/data
  mount -t proc proc proc
  exec chroot . /usr/bin/setpriv --bounding-set=-all --inh-caps=-all --no-new-privs \
    /usr/bin/env -i HOME=/home/user PATH=/env/bin:/usr/bin LD_LIBRARY_PATH=/usr/lib/wsl/lib OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
    /bin/sh -c "cd $work && exec \"\$@\"" sh "$@"
' bash "$@"
