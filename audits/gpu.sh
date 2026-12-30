#!/bin/bash
# Wait for a free GPU slot, then run. One GPU job at a time, on every script that uses the same lock file.
export AUDIT_GPU=1
exec flock "${GPU_LOCK:-/tmp/gpu.lock}" "$@"
