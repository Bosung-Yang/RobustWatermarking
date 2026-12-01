#!/bin/bash
# Create the spot L4 VM (run from the wmbench folder). Zone a first, then zone b (same region, same
# price) if a has no spot capacity. No argument may contain spaces (gcloud.cmd under Git Bash).
#   GCLOUD=<path to gcloud> bash gcp/create_vm.sh <project> <bucket> [budget_usd] [rate_usd]
set -u
G=${GCLOUD:-gcloud}
P=$1
B=$2
BUDGET=${3:-13}
RATE=${4:-0.32}
for Z in asia-northeast3-a asia-northeast3-b; do
  if "$G" compute instances create wm-l4 --project=$P --zone=$Z --machine-type=g2-standard-4 \
      --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE \
      --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release \
      --boot-disk-size=60GB --boot-disk-type=pd-balanced --scopes=storage-rw,logging-write \
      --metadata=wm-bucket=$B,wm-budget-usd=$BUDGET,wm-rate-usd=$RATE \
      --metadata-from-file=startup-script=gcp/startup.sh; then
    echo "created wm-l4 in $Z"
    exit 0
  fi
  echo "zone $Z failed"
done
exit 1
