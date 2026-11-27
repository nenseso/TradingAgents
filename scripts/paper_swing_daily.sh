#!/bin/zsh
# Daily forward paper-trading run for launchd; a macOS notification flags a failure or a drawdown stop.
cd "${0:A:h}/.." || exit 1

notify_user() {
  local journal=$1 msg=$2
  if ! osascript - "$msg" <<'APPLESCRIPT' 2>>"$journal/run.log"
on run argv
  display notification (item 1 of argv) with title "Swing paper trading"
end run
APPLESCRIPT
  then
    print -r -- "NOTIFY_FAILED: $msg" >> "$journal/run.log"
    return 1
  fi
  return 0
}

run_paper_track() {
  local label=$1 start=$2 end_arg=$3 config=$4 journal=$5 stop_label=$6
  mkdir -p "$journal"
  # stderr (library deprecation noise, or the error on failure) is logged only when the run fails.
  local out rc notify_rc=0
  out=$(PYTHONPATH=. .venv/bin/python scripts/research_swing.py --paper "$start" \
    --end "$end_arg" --config-json "$config" \
    --journal-dir "$journal" 2>"$journal/last_stderr.log")
  rc=$?
  print -r -- "== $(date '+%F %T %Z') exit $rc" >> "$journal/run.log"
  print -r -- "$out" >> "$journal/run.log"
  if (( rc )); then
    cat "$journal/last_stderr.log" >> "$journal/run.log"
    notify_user "$journal" "$label failed; see run.log" || notify_rc=1
  else
    if [[ $out == *ALERT:* ]]; then
      notify_user "$journal" "$label raised an execution/data ALERT; see run.log" || notify_rc=1
    fi
    if [[ $out == *STOP:* ]]; then
      notify_user "$journal" "$label breached $stop_label drawdown: stop the strategy" || notify_rc=1
    fi
  fi
  if (( rc )); then
    return $rc
  fi
  return $notify_rc
}

# Configure via environment variables (or override in a local wrapper script):
#   PAPER_START_DATE  - Forward paper start date (YYYY-MM-DD), required
#   PAPER_END_DATE    - Reference end date (YYYY-MM-DD), required
#   PAPER_CONFIG_JSON - Path to frozen strategy JSON, required
#   PAPER_JOURNAL_DIR - Output journal directory, required
#   PAPER_LABEL       - Display label for notifications (optional)
#   PAPER_STOP_LABEL  - Drawdown stop label for notifications (optional, default: "20%")

if [[ -z "${PAPER_START_DATE:-}" || -z "${PAPER_END_DATE:-}" || -z "${PAPER_CONFIG_JSON:-}" || -z "${PAPER_JOURNAL_DIR:-}" ]]; then
  print -u2 -- "Usage: PAPER_START_DATE=YYYY-MM-DD PAPER_END_DATE=YYYY-MM-DD PAPER_CONFIG_JSON=path/to/selection.json PAPER_JOURNAL_DIR=results/paper_swing/run $0"
  exit 2
fi

if [[ ! -f "$PAPER_CONFIG_JSON" ]]; then
  print -u2 -- "Error: config JSON not found: $PAPER_CONFIG_JSON"
  exit 1
fi

run_paper_track \
  "${PAPER_LABEL:-Swing paper track}" \
  "$PAPER_START_DATE" \
  "$PAPER_END_DATE" \
  "$PAPER_CONFIG_JSON" \
  "$PAPER_JOURNAL_DIR" \
  "${PAPER_STOP_LABEL:-20%}"
