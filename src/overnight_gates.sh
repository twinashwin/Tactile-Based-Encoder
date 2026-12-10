#!/usr/bin/env bash
# Restarted by the watchdog after a power cut. Finishes the random-split folds,
# then runs the session-split version. Both pick up where they left off.
set -u
cd "$(dirname "$0")" || exit 1
bash ftl_all_folds.sh
bash grouped_all_folds.sh
