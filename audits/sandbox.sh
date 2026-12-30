#!/bin/bash
# Run a command inside a throwaway root: no network, no home folder, no other drives, no saved logins.
#   sandbox.sh SRC WORKDIR COMMAND...
# SRC is the version under test (writable copy at /src). Settings come from two variables:
#   AUDIT_ENV   a Python environment, seen as /env (read only)
#   AUDIT_DATA  a folder of prepared data sets, seen as /data (read only)
set -eu
src=$(realpath "$1"); work=$2; shift 2
root=$(mktemp -d /tmp/sandbox-XXXXXX); trap 'rmdir "$root"' EXIT
export src work root AUDIT_ENV AUDIT_DATA
unshare --user --map-root-user --mount --net --pid --fork --ipc bash -c '
  set -eu
  mount -t tmpfs tmpfs "$root"; cd "$root"
  mkdir -p src env data dev proc tmp home/user usr etc sys
  mount --rbind "$src" src
  mount --rbind /usr usr   # owned by the real root, so it cannot be written from here
  mount --bind "$AUDIT_ENV" env; mount -o remount,ro,bind env
  mount --bind "$AUDIT_DATA" data; mount -o remount,ro,bind data
  for l in bin lib lib64 sbin; do ln -s usr/$l $l; done
  cp /etc/ld.so.cache /etc/passwd /etc/group etc/ 2>/dev/null || true
  for d in null zero random urandom dxg; do [ -e /dev/$d ] && { touch dev/$d; mount --bind /dev/$d dev/$d; }; done
  mkdir -p dev/shm workspace; ln -s /data workspace/data   # one audited loop reads /workspace/data
  mount -t proc proc proc
  exec chroot . /usr/bin/setpriv --bounding-set=-all --inh-caps=-all --no-new-privs \
    /usr/bin/env -i HOME=/home/user PATH=/env/bin:/usr/bin LD_LIBRARY_PATH=/usr/lib/wsl/lib OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
    ${AUDIT_VARS:-} /bin/sh -c "cd $work && exec \"\$@\"" sh "$@"
' bash "$@"
