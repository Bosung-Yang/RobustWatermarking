# Long runs on a Google Cloud spot GPU VM

These scripts ran the slow detections (Tree-Ring and Gaussian Shading need a DDIM inversion per detection, plus the
SyncSeal and one-axis-shift add-ons) on one spot VM (`g2-standard-4`, one L4 GPU) with a hard budget.

| File | Role |
|---|---|
| `run_gcp.py` | job runner: `plan` (what is left and the projected cost; CPU only), `selftest` (GPU checks), `run` (all jobs) |
| `startup.sh` | VM `startup-script`: on every boot, fetches `code.tar` from the bucket and starts `vm_main.sh` |
| `vm_main.sh` | usage metering, budget cap, stall detection, bucket sync every 10 minutes, one-time install, runner restarts |
| `requirements-gcp.txt` | package versions for the VM (Linux, CUDA 12.6 wheels) |
| `make_bundle.py` | builds the upload bundle `<root>/gcp_bundle/{code.tar, data.tar, manifest.json}` (`--exp1`, `--sync` add the data of those jobs) |
| `watchdog.py` | runs locally: restarts the VM after a spot preemption, exits when the VM stops by itself |
| `fetch_results.py` | downloads `gs://<bucket>/out/`, checks every CSV against the local one, and with `--merge` replaces it |

## Jobs (`run_gcp.py run`)

Each job skips the (image, chain) pairs already in its CSV, so a preemption loses about a minute of rows.

1. `gs_p1`: Gaussian Shading on the 8 same-area strips and 14 one-axis shifts.
2. `gvs_p3`: Guidance-VS on the same 22 chains; then `posthoc`: the 8 post-hoc methods on the one-axis shifts
   (only when `data_exp1.tar` is present).
3. `p2`: Tree-Ring and Gaussian Shading on every crop-study chain, in blocks of images that alternate between the two
   methods. Chains filled with the unwatermarked original need `neg/<method>/`; they are caught up once it is there.
4. `negpool`: identity on the COCO negative pool, only with the instance metadata `wm-negpool=1`.
5. `sync`: SyncSeal in front of the 8 post-hoc decoders on the 25 input-handling chains (only when `data_sync.tar`,
   with the SyncSeal model and the covers, is present).

On the first boot, `selftest` measures batch sizes 1/4/8/16 and uses batching only if the batched results match the
single-image results.

## Cost safeguards

- Usage is counted every 30 seconds (plus 90 seconds per boot); spending = hours x `wm-rate-usd`.
- At `wm-budget-usd` the runner stops between blocks; above 103% it stops at once.
- No new rows and no heartbeat for 40 minutes, or three runner failures, also stop the VM.
- Every stop uploads the results to the bucket and powers the VM off (a stopped VM bills only its disk).

## Remote control through instance metadata

| Key | Meaning |
|---|---|
| `wm-bucket` | bucket name |
| `wm-budget-usd`, `wm-rate-usd` | budget and hourly rate in USD |
| `wm-negpool=1` | run `negpool` from the next block |
| `wm-stop=1` | stop between blocks |
| `wm-resume=<new value>` | allow a restart after a stop (e.g. after raising the budget) |

## Procedure

```
python gcp/run_gcp.py --root <work dir> plan
python gcp/make_bundle.py --root <work dir>
gcloud storage buckets create gs://BUCKET --location=REGION --uniform-bucket-level-access --public-access-prevention
gcloud storage cp <work dir>/gcp_bundle/code.tar <work dir>/gcp_bundle/data.tar gs://BUCKET/bundle/
GCLOUD=<path to gcloud> bash gcp/create_vm.sh PROJECT BUCKET [budget_usd] [rate_usd]
python gcp/watchdog.py --project PROJECT --vm VM --zone ZONE --bucket BUCKET
gcloud storage cat gs://BUCKET/out/state/progress.json
python gcp/fetch_results.py --bucket BUCKET --root <work dir> --merge
```

Delete the VM, its disk and the bucket when you are done; a stopped VM and a bucket still bill for storage.
