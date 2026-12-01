#!/bin/bash
# GCE startup script (instance metadata "startup-script"). Runs as root on every boot, including the
# restarts after a spot preemption: fetches the code from the bucket (so a new code.tar is a hotfix)
# and starts gcp/vm_main.sh as its own systemd unit, so this script returns at once.
export PATH=$PATH:/usr/local/bin:/snap/bin
W=/opt/wm
mkdir -p $W/state
exec >>$W/state/startup.log 2>&1
BUCKET=$(curl -sf -H "Metadata-Flavor: Google" \
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/wm-bucket)
echo "$(date -u +%FT%TZ) startup (bucket $BUCKET)"
rm -f $W/code.tar
for i in 1 2 3 4 5 6; do
  gcloud storage cp "gs://$BUCKET/bundle/code.tar" $W/code.tar && break
  sleep 10
done
if [ -s $W/code.tar ] && rm -rf $W/code.new && mkdir $W/code.new && tar -xf $W/code.tar -C $W/code.new; then
  rm -rf $W/code && mv $W/code.new $W/code
fi
[ -f $W/code/gcp/vm_main.sh ] || { echo "no code"; exit 1; }
systemd-run --unit=wm-main --collect /bin/bash $W/code/gcp/vm_main.sh
