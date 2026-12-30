#!/bin/bash
# Get the audited repositories (read only, pinned) and their public data. Nothing from them is copied into this repo.
#   AUDIT_ENV=/path/to/env audits/fetch.sh
set -eu
cd "$(dirname "$0")"; mkdir -p repos data
get() { [ -d "repos/$1" ] || git -c credential.helper= clone -q "https://github.com/$2.git" "repos/$1"; git -C "repos/$1" cat-file -e "$3^{commit}"; }
get ladder PraljakReps/autoresearch-ladder e3e2853
get cpu surya0901/autoresearch-cpu 91cbbea
get micrograd scott-goodfire/logbook-autoresearch-and-micrograd 7dc54ba
get mnist andrewromewo/mnist-autoresearch 671df91
mkdir -p data/autoresearch-cpu
[ -f data/autoresearch-cpu/input.txt ] || curl -sSfL -o data/autoresearch-cpu/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
"$AUDIT_ENV/bin/python" - <<'P'
from torchvision import datasets
datasets.MNIST("data/mnist", download=True)
datasets.CIFAR100("data/torchvision", download=True)
P
