#!/usr/bin/env bash

set -e

if [[ "$#" -ne 1 ]]; then
  echo "Usage: git release <version>" >&2
  exit 1
fi

version="$1"

# Tag the promoted dev commit: it is in main and in dev, so dev needs no sync back.
git fetch origin
git merge-base --is-ancestor origin/dev origin/main || { echo "Promote dev to main first" >&2; exit 1; }
git tag -a "$version" origin/dev -m "$version"
git push origin "$version"
