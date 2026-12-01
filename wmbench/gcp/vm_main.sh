#!/bin/bash
# Main loop of the wmbench spot VM. startup.sh starts it as systemd unit wm-main on every boot
# (the first one and every restart after a spot preemption).
#   STOP file   finished / budget / failed earlier -> power off again, unless metadata wm-resume changed
#   meter       +30 s to state/usage_seconds every 30 s (+90 s per boot); hard cap at 103% of the budget
#   stall guard no new result rows and no heartbeat for 40 min -> stop
#   sync        results + state to gs://<bucket>/out/ every 10 min and at every stop
#   setup       once: python 3.12 venv with the local package versions, data bundle, earlier results
#   extras      every boot, no-op once done: exp1 bundle (post-hoc direction shifts), SyncSeal bundle,
#               invisible-watermark
#   runner      gcp/run_gcp.py run: exit 0 done, 2 selftest failed, 3 budget, 4 stopped, 5 waiting for neg/
set -u
export PATH=$PATH:/usr/local/bin:/snap/bin HOME=/root PYTHONUNBUFFERED=1
W=/opt/wm
DATA=$W/data
RUN=$DATA/runs/crop300
EXP1=$DATA/runs/exp1
ST=$W/state
mkdir -p "$ST"
exec >>"$ST/main.log" 2>&1

md() { curl -sf -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
log() { echo "$(date -u +%FT%TZ) $*"; }
BUCKET=$(md wm-bucket)

add_usage() {
  local s
  s=$(cat "$ST/usage_seconds" 2>/dev/null || echo 0)
  echo $(( s + $1 )) > "$ST/usage_seconds.tmp" && mv "$ST/usage_seconds.tmp" "$ST/usage_seconds"
}

sync_pairs() {  # local results folder, bucket path
  echo "$RUN/results_crop out/results_crop"
  echo "$RUN/results_negpool out/results_negpool"
  echo "$EXP1/results_dirshift out/exp1/results_dirshift"
  echo "$EXP1/results_preprocess_sync out/exp1/results_preprocess_sync"
}

sync_out() {
  local src dst
  while read -r src dst; do
    [ -d "$src" ] && gcloud storage rsync "$src" "gs://$BUCKET/$dst" --quiet
  done < <(sync_pairs)
  gcloud storage rsync "$ST" "gs://$BUCKET/out/state" --delete-unmatched-destination-objects --quiet
}

halt() {
  log "halt: $1"
  echo "$1" > "$ST/STOP"
  sync_out
  shutdown -h now
  exit 0
}

find_uv() {  # prints the uv binary; installs uv from PyPI (or the official installer) if needed
  local UV py
  UV=$(command -v uv)
  for py in python3 /opt/conda/bin/python; do
    [ -n "$UV" ] && break
    "$py" -m pip install -q --upgrade uv >&2 2>/dev/null ||
      "$py" -m pip install -q --upgrade --break-system-packages uv >&2 2>/dev/null || continue
    UV=$("$py" -c "import uv; print(uv.find_uv_bin())" 2>/dev/null)
  done
  if [ -z "$UV" ]; then  # stdout is the return value: installer output goes to stderr
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin INSTALLER_NO_MODIFY_PATH=1 sh >&2
    UV=/usr/local/bin/uv
  fi
  [ -x "$UV" ] && echo "$UV"
}

log "boot (bucket $BUCKET)"
add_usage 90
touch "$ST/heartbeat"

if [ -f "$ST/STOP" ]; then
  tok=$(md wm-resume)
  if [ -n "$tok" ] && [ "$tok" != "$(cat "$ST/resume_token" 2>/dev/null)" ]; then
    echo "$tok" > "$ST/resume_token"
    rm -f "$ST/STOP" "$ST/fails"
    log "resume ($tok)"
    sync_out
  else
    log "STOP=$(cat "$ST/STOP"): powering off"
    sync_out
    shutdown -h now
    exit 0
  fi
fi

# meter + hard budget cap + stall guard + periodic sync
(
  n=0
  while sleep 30; do
    add_usage 30
    n=$(( n + 1 ))
    budget=$(md wm-budget-usd)
    rate=$(md wm-rate-usd)
    if awk -v s="$(cat "$ST/usage_seconds")" -v r="${rate:-0.32}" -v b="${budget:-13}" \
         'BEGIN { exit !(s / 3600 * r > b * 1.03 + 0.05) }'; then
      pkill -TERM -f run_gcp.py
      sleep 20
      halt budget_hard
    fi
    if [ -z "$(find "$RUN/results_crop" "$RUN/results_negpool" "$EXP1/results_dirshift" \
               "$EXP1/results_preprocess_sync" "$ST/heartbeat" -mmin -40 2>/dev/null | head -1)" ]; then
      pkill -TERM -f run_gcp.py
      sleep 20
      halt stalled
    fi
    [ $(( n % 20 )) -eq 0 ] && sync_out
  done
) &

setup() {
  [ -f "$W/.setup_done" ] && return 0
  log "setup: NVIDIA driver"; touch "$ST/heartbeat"
  for _ in $(seq 60); do nvidia-smi > /dev/null 2>&1 && break; sleep 10; done
  nvidia-smi || return 1
  log "setup: uv + python 3.12 + packages"; touch "$ST/heartbeat"
  local UV src dst
  UV=$(find_uv) || return 1
  [ -x "$W/venv/bin/python" ] || "$UV" venv --python 3.12 "$W/venv" || return 1
  "$UV" pip install --python "$W/venv/bin/python" -r "$W/code/gcp/requirements-gcp.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match || return 1
  log "setup: data bundle"; touch "$ST/heartbeat"
  mkdir -p "$DATA"
  gcloud storage cp "gs://$BUCKET/bundle/data.tar" "$W/data.tar" || return 1
  tar -xf "$W/data.tar" -C "$DATA" || return 1
  rm -f "$W/data.tar"
  while read -r src dst; do  # rows written by an earlier VM win over the bundle copy
    mkdir -p "$src"
    gcloud storage rsync "gs://$BUCKET/$dst" "$src" --quiet 2>/dev/null
  done < <(sync_pairs)
  touch "$W/.setup_done"
  log "setup: done"; touch "$ST/heartbeat"
}

extras() {
  if [ ! -f "$W/.exp1_done" ] && gcloud storage ls "gs://$BUCKET/bundle/data_exp1.tar" > /dev/null 2>&1; then
    log "extras: exp1 bundle"; touch "$ST/heartbeat"
    gcloud storage cp "gs://$BUCKET/bundle/data_exp1.tar" "$W/data_exp1.tar" &&
      tar -xf "$W/data_exp1.tar" -C "$DATA" && rm -f "$W/data_exp1.tar" && touch "$W/.exp1_done"
  fi
  if [ ! -f "$W/.sync_done" ] && gcloud storage ls "gs://$BUCKET/bundle/data_sync.tar" > /dev/null 2>&1; then
    log "extras: SyncSeal bundle"; touch "$ST/heartbeat"
    gcloud storage cp "gs://$BUCKET/bundle/data_sync.tar" "$W/data_sync.tar" &&
      tar -xf "$W/data_sync.tar" -C "$DATA" && rm -f "$W/data_sync.tar" && touch "$W/.sync_done"
  fi
  if ! "$W/venv/bin/python" -c "import imwatermark" 2> /dev/null; then
    log "extras: invisible-watermark without dependencies (cv2 comes from opencv-python-headless)"
    local UV
    UV=$(find_uv) && "$UV" pip install --python "$W/venv/bin/python" --no-deps invisible-watermark==0.2.0
  fi
  touch "$ST/heartbeat"
}

for i in 1 2 3; do
  setup && break
  log "setup failed ($i)"
  sleep 60
done
[ -f "$W/.setup_done" ] || halt setup_failed
extras

cd "$W/code" || halt no_code
while true; do
  touch "$ST/heartbeat"
  "$W/venv/bin/python" gcp/run_gcp.py --root "$DATA" --state "$ST" run >> "$ST/run.log" 2>&1
  rc=$?
  log "run_gcp.py exit $rc"
  case $rc in
    0) halt done ;;
    2) halt selftest_failed ;;
    3) halt budget ;;
    4) halt stopped ;;
    5) halt wait_neg ;;
    143) sleep 120 ;;  # SIGTERM: the VM is going down
    *)
      f=$(( $(cat "$ST/fails" 2>/dev/null || echo 0) + 1 ))
      echo $f > "$ST/fails"
      [ $f -ge 3 ] && halt failed
      sleep 30
      ;;
  esac
done
