#!/bin/bash
# patchset.sh NAME - make the vLLM install carry patch set NAME (/opt/qwen4/patchsets/NAME.tgz + NAME.sha):
# v1 = snailbrainx sm80 diff of 2026-12-04 (c6db5b5), v4 = the one of 2026-12-08 (fe4228b). Idempotent; start.sh calls it
# when the env file sets PATCHSET, so a profile always starts on the files it was measured with (also at boot).
set -u
P=/opt/qwen4/patchsets; V=/opt/qwen4/venv/lib/python3.12/site-packages/vllm
[ -f "$P/$1.tgz" ] && [ -f "$P/$1.sha" ] || { echo "patchset: no $P/$1.tgz"; exit 1; }
if (cd $V && sha256sum -c --quiet "$P/$1.sha" >/dev/null 2>&1); then echo "patchset $1 in place"; exit 0; fi
tar xzf "$P/$1.tgz" -C $V || exit 1
while read -r _ f; do rm -f "$(dirname "$V/$f")/__pycache__/$(basename "$f" .py)".*.pyc; done < "$P/$1.sha"
(cd $V && sha256sum -c --quiet "$P/$1.sha") && echo "patchset $1 applied"
