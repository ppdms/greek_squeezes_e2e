#!/bin/bash
# One-time setup of the AWS project for launchers/aws.py, run by its owner, signed in with the AWS CLI (`aws login`):
#   1. the bucket TROGS26_AWS_BUCKET in TROGS26_AWS_REGION (eu-north-1): public access blocked, unfinished multipart
#      uploads (a reclaimed instance's) removed after a day;
#   2. the role and instance profile TROGS26_AWS_ROLE (trogs26-runner) the job instances run as: they read and write
#      that bucket and nothing else;
#   3. requests to raise the project's GPU quotas, which are 0 in a new project: G and VT spot instances (L-3819A6DF)
#      to G_SPOT vCPU (64: four g6e.4xlarge at once) and on-demand (L-DB2E81BA) to G_ON_DEMAND (32), the fallback.
#      AWS reviews them (hours to days); `aws service-quotas list-requested-service-quota-change-history
#      --service-code ec2` shows where they are;
#   4. with TROGS26_AWS_ALERT_EMAIL set, a monthly cost budget of TROGS26_AWS_LIMIT_USD (120) without credits, which
#      emails at 50, 80 and 100 per cent of it.
# Before it: the project must be on the paid plan, which GPU instances need (AWS console, Billing and Cost Management,
# upgrade the plan; the remaining credits carry over), with a spend limit if wanted. Every step is skipped when its
# resource exists. The bucket, role and budget cost nothing while empty or idle.
set -euo pipefail
REGION=${TROGS26_AWS_REGION:-eu-north-1}
BUCKET=${TROGS26_AWS_BUCKET:?set TROGS26_AWS_BUCKET to a new, globally unique bucket name}
ROLE=${TROGS26_AWS_ROLE:-trogs26-runner}
LIMIT=${TROGS26_AWS_LIMIT_USD:-120}
G_SPOT=${G_SPOT:-64}
G_ON_DEMAND=${G_ON_DEMAND:-32}
export AWS_REGION=$REGION
[ -n "${TROGS26_AWS_PROFILE:-}" ] && export AWS_PROFILE=$TROGS26_AWS_PROFILE
PROJECT=$(aws sts get-caller-identity --query Account --output text)
PLAN=$(aws freetier get-account-plan-state --region us-east-1 --query accountPlanType --output text 2>/dev/null || echo unknown)
echo "project $PROJECT, plan $PLAN, region $REGION"
[ "$PLAN" = FREE ] && echo "the free plan cannot launch GPU instances: upgrade the plan in the console first" >&2

if aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
    echo "bucket $BUCKET exists"
else
    aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration "LocationConstraint=$REGION" >/dev/null
    aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
        BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
    aws s3api put-bucket-lifecycle-configuration --bucket "$BUCKET" --lifecycle-configuration \
        '{"Rules": [{"ID": "unfinished-uploads", "Status": "Enabled", "Filter": {"Prefix": ""},
                     "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 1}}]}'
    echo "bucket $BUCKET created"
fi

if aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
    echo "role $ROLE exists"
else
    aws iam create-role --role-name "$ROLE" --tags Key=trogs26,Value=runner --assume-role-policy-document \
        '{"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"},
                                                  "Action": "sts:AssumeRole"}]}' >/dev/null
    echo "role $ROLE created"
fi
aws iam put-role-policy --role-name "$ROLE" --policy-name trogs26-bucket --policy-document "{
    \"Version\": \"2012-10-17\",
    \"Statement\": [
        {\"Effect\": \"Allow\", \"Action\": \"s3:ListBucket\", \"Resource\": \"arn:aws:s3:::$BUCKET\"},
        {\"Effect\": \"Allow\", \"Action\": [\"s3:GetObject\", \"s3:PutObject\", \"s3:AbortMultipartUpload\"],
         \"Resource\": \"arn:aws:s3:::$BUCKET/*\"}]}"
if aws iam get-instance-profile --instance-profile-name "$ROLE" >/dev/null 2>&1; then
    echo "instance profile $ROLE exists"
else
    aws iam create-instance-profile --instance-profile-name "$ROLE" >/dev/null
    aws iam add-role-to-instance-profile --instance-profile-name "$ROLE" --role-name "$ROLE"
    echo "instance profile $ROLE created (EC2 sees it after a few seconds)"
fi

quota() {  # code, wanted vCPU
    local have
    have=$(aws service-quotas get-service-quota --service-code ec2 --quota-code "$1" --query Quota.Value --output text)
    if [ "${have%.*}" -ge "$2" ]; then
        echo "quota $1: $have vCPU"
    elif aws service-quotas list-requested-service-quota-change-history-by-quota --service-code ec2 \
            --quota-code "$1" --query 'RequestedQuotas[?Status==`PENDING` || Status==`CASE_OPENED`]' \
            --output text | grep -q .; then
        echo "quota $1: $have vCPU, a request is open"
    else
        aws service-quotas request-service-quota-increase --service-code ec2 --quota-code "$1" \
            --desired-value "$2" --query RequestedQuota.Status --output text | sed "s/^/quota $1: requested $2, /"
    fi
}
quota L-3819A6DF "$G_SPOT"
quota L-DB2E81BA "$G_ON_DEMAND"

if [ -n "${TROGS26_AWS_ALERT_EMAIL:-}" ]; then
    if aws budgets describe-budget --account-id "$PROJECT" --budget-name trogs26 >/dev/null 2>&1; then
        echo "budget trogs26 exists"
    else
        alert() {
            printf '{"Notification": {"NotificationType": "ACTUAL", "ComparisonOperator": "GREATER_THAN", "Threshold": %s, "ThresholdType": "PERCENTAGE"}, "Subscribers": [{"SubscriptionType": "EMAIL", "Address": "%s"}]}' \
                "$1" "$TROGS26_AWS_ALERT_EMAIL"
        }
        aws budgets create-budget --account-id "$PROJECT" --budget "{
            \"BudgetName\": \"trogs26\", \"BudgetType\": \"COST\", \"TimeUnit\": \"MONTHLY\",
            \"BudgetLimit\": {\"Amount\": \"$LIMIT\", \"Unit\": \"USD\"},
            \"CostTypes\": {\"IncludeCredit\": false, \"IncludeRefund\": false}}" \
            --notifications-with-subscribers "[$(alert 50), $(alert 80), $(alert 100)]"
        echo "budget trogs26: $LIMIT USD a month, alerts to $TROGS26_AWS_ALERT_EMAIL"
    fi
fi
echo "then: export TROGS26_AWS_BUCKET=$BUCKET; python launchers/aws.py status"
