#!/bin/bash
# Make a project able to run trogs26 job VMs (launchers/gcp.py): created, linked to the billing account, Compute
# Engine enabled, a request for one GPU in all regions, and the runner service account, which may manage the
# project's VMs (a job VM deletes itself) and read and write the job bucket.
#
#     gcp/add_project.sh trogs26-gpu3
#
# Another account: TROGS26_GCP_BILLING (billing account id), TROGS26_GCP_BUCKET (bucket name, created in the project
# if it does not exist, in TROGS26_GCP_BUCKET_LOCATION, default us-central1: give the first project of
# TROGS26_GCP_PROJECTS first) and TROGS26_GCP_EMAIL (the contact of the quota requests).
#
# Prints the project's granted GPU quota at the end (the request is decided by Google, usually within minutes).
# Running it again on a project finishes what is missing.
set -euo pipefail
P=${1:?usage: gcp/add_project.sh <project id>}
BILLING=${TROGS26_GCP_BILLING:-01FD30-EE2ACC-DC0946}
BUCKET=gs://${TROGS26_GCP_BUCKET:-trogs26-541485613110}
EMAIL=${TROGS26_GCP_EMAIL:-me@ppdms.gr}
SA=trogs26-runner@$P.iam.gserviceaccount.com
gcloud projects describe "$P" >/dev/null 2>&1 || gcloud projects create "$P" --name="trogs26 ${P#trogs26-}"
[ "$(gcloud billing projects describe "$P" --format='value(billingAccountName)')" = "billingAccounts/$BILLING" ] \
    || gcloud billing projects link "$P" --billing-account=$BILLING >/dev/null
gcloud services enable compute.googleapis.com cloudquotas.googleapis.com iam.googleapis.com --project="$P"
gcloud storage buckets describe "$BUCKET" >/dev/null 2>&1 || gcloud storage buckets create "$BUCKET" --project="$P" \
    --location="${TROGS26_GCP_BUCKET_LOCATION:-us-central1}" --uniform-bucket-level-access
request() {  # quota id, preference id; a preference that exists is left alone
    gcloud beta quotas preferences describe "$2" --project="$P" >/dev/null 2>&1 && return
    gcloud beta quotas preferences create --service=compute.googleapis.com --quota-id="$1" --preferred-value=1 \
        --preference-id="$2" --project="$P" --email="$EMAIL" \
        --justification="One GPU per training job of a research project on reading Greek squeezes." >/dev/null
}
request GPUS-ALL-REGIONS-per-project gpus-all-regions-1
gcloud iam service-accounts describe "$SA" --project="$P" >/dev/null 2>&1 \
    || gcloud iam service-accounts create trogs26-runner --project="$P" --display-name="trogs26 job runner"
gcloud projects add-iam-policy-binding "$P" --member="serviceAccount:$SA" --role=roles/compute.instanceAdmin.v1 \
    --condition=None >/dev/null
gcloud storage buckets add-iam-policy-binding $BUCKET --member="serviceAccount:$SA" --role=roles/storage.objectAdmin \
    >/dev/null
sleep 90
gcloud compute project-info describe --project="$P" --format=json \
    | python3 -c "import json,sys; print('$P', [(q['metric'], q['limit']) for q in json.load(sys.stdin)['quotas'] if q['metric'] == 'GPUS_ALL_REGIONS'])"
