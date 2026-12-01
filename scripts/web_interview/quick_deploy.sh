#!/bin/bash

# =============================================================================
# Quick Deploy Script for GCP Cloud Run for Interview with Persistent Storage
# =============================================================================

# TODO: CONFIGURATION (fill this)
PROJECT_ID="..."
SERVICE_NAME="..."
REGION="..."
BUCKET_NAME="...-${PROJECT_ID}"

# We build a comma-separated string of env vars to pass to Cloud Run
NON_SENSITIVE_VARS=""
NON_SENSITIVE_VARS+="MODEL_NAME=gpt-4.1-mini,"
NON_SENSITIVE_VARS+="MAX_EVENTS_LEN=20,"
NON_SENSITIVE_VARS+="MAX_CONSIDERATION_ITERATIONS=10,"
NON_SENSITIVE_VARS+="USE_BASELINE_PROMPT=false,"
NON_SENSITIVE_VARS+="EVAL_MODE=false,"
NON_SENSITIVE_VARS+="COMPLETION_METRIC=minimum_threshold,"

# Directories (Pointing to the Persistent Mount /app/data)
NON_SENSITIVE_VARS+="LOGS_DIR=/app/data/logs,"
NON_SENSITIVE_VARS+="DATA_DIR=/app/data/data,"
NON_SENSITIVE_VARS+="INTERVIEW_PLAN_PATH=/app/data/configs/topics.json,"
NON_SENSITIVE_VARS+="USER_PORTRAIT_PATH=/app/data/configs/user_portrait.json,"

# Exploration planner config
NON_SENSITIVE_VARS+="EXPLORATION_PLANNER_TURN_TRIGGER=3,"
NON_SENSITIVE_VARS+="EXPLORATION_PLANNER_NUM_ROLLOUTS=3,"
NON_SENSITIVE_VARS+="EXPLORATION_PLANNER_ROLLOUT_HORIZON=3,"
NON_SENSITIVE_VARS+="EXPLORATION_PLANNER_MAX_QUESTIONS=5,"
NON_SENSITIVE_VARS+="EXPLORATION_PLANNER_ALPHA=1,"
NON_SENSITIVE_VARS+="EXPLORATION_PLANNER_BETA=1,"
NON_SENSITIVE_VARS+="EXPLORATION_PLANNER_GAMMA=0.5,"
NON_SENSITIVE_VARS+="EXPLORATION_PLANNER_MIN_NOVELTY=3,"

# Security (see src/main_flask.py). FLASK_SECRET_KEY is mandatory in production.
NON_SENSITIVE_VARS+="SPARKME_ENV=production,"
NON_SENSITIVE_VARS+="ENABLE_DEBUG_ROUTES=false,"
# Only needed if the pages are served from another domain than the API:
# NON_SENSITIVE_VARS+="ALLOWED_ORIGINS=https://your-domain.example,"

# LLM calls: concurrency cap, retries, JSON metrics in Cloud Logging
NON_SENSITIVE_VARS+="LLM_MAX_CONCURRENCY=32,"
NON_SENSITIVE_VARS+="LLM_MAX_RETRIES=4,"
NON_SENSITIVE_VARS+="CHECKPOINT_EVERY_TURNS=1,"

# Session Defaults
NON_SENSITIVE_VARS+="SESSION_TIMEOUT_MINUTES=30,"
NON_SENSITIVE_VARS+="MEMORY_THRESHOLD_FOR_UPDATE=15"

echo "================================================"
echo "Deploying to GCP Cloud Run with Cloud Storage"
echo "================================================"
echo "Project: $PROJECT_ID"
echo "Service: $SERVICE_NAME"
echo "Region: $REGION"
echo "Bucket: $BUCKET_NAME"
echo "================================================"

# Set project
gcloud config set project $PROJECT_ID

# Enable required APIs
echo "Enabling APIs..."
gcloud services enable run.googleapis.com
gcloud services enable storage.googleapis.com

# Create Cloud Storage bucket for persistent data
echo "Creating Cloud Storage bucket..."
gsutil mb -p $PROJECT_ID -l $REGION gs://$BUCKET_NAME 2>/dev/null || echo "Bucket already exists"

# 3. SYNC CONFIGS (The Fix for 'Mount Masking')
# We upload your local ./data files to the bucket BEFORE deploying.
# This ensures the app can see them when the bucket is mounted.
echo "📂 Syncing local config files to Bucket..."
# gcloud storage cp -r ./data/sample_user_profiles gs://$BUCKET_NAME/
gcloud storage cp -r ./data/configs gs://$BUCKET_NAME/

# Deploy to Cloud Run with mounted storage (Gen2)
# Why these flags:
#  --min-instances 1 / --max-instances 1: interviews live in the memory of one
#    process. A second instance would not know them, and scaling to zero
#    would end every interview in progress. One 2-vCPU instance handles a
#    few dozen simultaneous interviews (LLM calls are I/O bound).
#  --no-cpu-throttling: the note-taker and the planner keep working between
#    HTTP requests; with the default throttling they stall.
#  --session-affinity: keeps a participant on the same instance during
#    redeployments.
echo "Deploying to Cloud Run..."
gcloud run deploy $SERVICE_NAME \
  --source . \
  --region $REGION \
  --platform managed \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --timeout 300 \
  --min-instances 1 \
  --max-instances 1 \
  --no-cpu-throttling \
  --session-affinity \
  --concurrency 80 \
  --set-env-vars "$NON_SENSITIVE_VARS" \
  --set-secrets "OPENAI_API_KEY=openai-api-key:latest" \
  --set-secrets "FLASK_SECRET_KEY=flask-secret-key:latest" \
  --add-volume name=data,type=cloud-storage,bucket=$BUCKET_NAME \
  --add-volume-mount volume=data,mount-path=/app/data

# Monitoring (run once, adapt the values):
# 1. Log-based metric on the JSON line written for each LLM call:
#   gcloud logging metrics create sparkme_llm_errors \
#     --description="Failed LLM calls" \
#     --log-filter='resource.type="cloud_run_revision" AND jsonPayload.event="llm_call" AND jsonPayload.ok=false'
# 2. Uptime check on $SERVICE_URL/health and an alert policy on the metric
#    above, from Cloud Monitoring > Alerting.
# 3. A billing budget with e-mail alerts:
#   gcloud billing budgets create --billing-account=<ACCOUNT_ID> \
#     --display-name="SparkMe" --budget-amount=500EUR \
#     --threshold-rule=percent=0.5 --threshold-rule=percent=0.9

# Get the URL
echo ""
echo "================================================"
echo "Deployment complete!"
SERVICE_URL=$(gcloud run services describe $SERVICE_NAME --region $REGION --format 'value(status.url)')
echo ""
echo "Share this link with users:"
echo "   $SERVICE_URL/login"
echo ""
echo "Health check:"
echo "   $SERVICE_URL/health"
echo ""
echo "Data stored in:"
echo "   gs://$BUCKET_NAME"
echo ""
echo "================================================"