#!/usr/bin/env python3
"""
Launch the RevIN full sweep as a SageMaker Training Job.

Uses boto3 directly (no sagemaker SDK) — works with any version.

Prerequisites
-------------
1. AWS CLI configured:  aws configure
2. Python packages:     pip install boto3

Usage
-----
# Dry run — prints the job config without submitting
python launch_sagemaker.py --dry-run

# Submit full sweep (all 5 tables)
python launch_sagemaker.py

# Submit only specific tables
python launch_sagemaker.py --tables 1,2,3

# Use on-demand instead of spot (more expensive, never interrupted)
python launch_sagemaker.py --no-spot

# Override instance type
python launch_sagemaker.py --instance-type ml.p3.2xlarge
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Launch RevIN SageMaker job")
parser.add_argument("--tables",        default="1,2,3,4,5",
                    help="Comma-separated table numbers (default: all)")
parser.add_argument("--instance-type", default="ml.g4dn.2xlarge",
                    help="SageMaker instance type (default: ml.g4dn.2xlarge, T4 GPU)")
parser.add_argument("--role-arn",      default=None,
                    help="SageMaker execution role ARN. Created automatically if omitted.")
parser.add_argument("--bucket",        default=None,
                    help="S3 bucket for checkpoints/output. Created automatically if omitted.")
parser.add_argument("--region",        default=None,
                    help="AWS region (defaults to your configured region).")
parser.add_argument("--no-spot",       action="store_true",
                    help="Use on-demand instead of managed spot instances.")
parser.add_argument("--max-wait-hrs",  type=float, default=48,
                    help="Max spot wait time in hours (default: 48).")
parser.add_argument("--epochs",        type=int,   default=100)
parser.add_argument("--patience",      type=int,   default=5)
parser.add_argument("--batch-size",    type=int,   default=32)
parser.add_argument("--parallel",      action="store_true",
                    help="Launch one job per dataset for Table 1 in parallel (same total cost, ~4× faster).")
parser.add_argument("--dry-run",       action="store_true",
                    help="Print config without submitting.")
args = parser.parse_args()

import boto3

# ── session / region ──────────────────────────────────────────────────────────
region = args.region or boto3.session.Session().region_name
if not region:
    print("No AWS region found. Run 'aws configure' or pass --region.")
    sys.exit(1)

session    = boto3.session.Session(region_name=region)
sm_client  = session.client("sagemaker")
s3_client  = session.client("s3")
iam_client = session.client("iam")
sts_client = session.client("sts")

try:
    identity = sts_client.get_caller_identity()
    account_id = identity["Account"]
    caller_arn = identity["Arn"]
except Exception as e:
    print(f"ERROR: Cannot authenticate with AWS: {e}")
    print("Run 'aws configure' and check your credentials.")
    sys.exit(1)

print(f"AWS account : {account_id}")
print(f"Caller      : {caller_arn}")
print(f"Region      : {region}")

# ── check / grant required permissions ───────────────────────────────────────
REQUIRED_POLICIES = [
    "arn:aws:iam::aws:policy/AmazonS3FullAccess",
    "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess",
    "arn:aws:iam::aws:policy/IAMFullAccess",
]

def _print_permissions_instructions(username: str):
    console = f"https://console.aws.amazon.com/iam/home#/users/details/{username}?section=permissions"
    print(f"""
ERROR: IAM user '{username}' lacks the required permissions and cannot grant
       them to itself. A one-time fix is needed in the AWS Console:

  1. Open: {console}
  2. Click "Add permissions" → "Attach policies directly"
  3. Search for and attach: AdministratorAccess
     (or at minimum: AmazonS3FullAccess, AmazonSageMakerFullAccess, IAMFullAccess)
  4. Click "Add permissions"
  5. Re-run this script.
""")

def attach_user_policies(username: str):
    """Attach required managed policies to the calling IAM user. Raises on access denied."""
    for policy_arn in REQUIRED_POLICIES:
        try:
            iam_client.attach_user_policy(UserName=username, PolicyArn=policy_arn)
            print(f"  Attached {policy_arn.split('/')[-1]}")
        except Exception as e:
            if "AlreadyAttached" in str(e):
                pass
            elif "AccessDenied" in str(e):
                raise  # propagate so caller can show instructions
            else:
                print(f"  Warning: could not attach {policy_arn.split('/')[-1]}: {e}")

# Extract username from the caller ARN (arn:aws:iam::ACCOUNT:user/NAME)
if ":user/" in caller_arn:
    iam_username = caller_arn.split(":user/")[-1]
    print(f"\nChecking IAM permissions for user: {iam_username}")
    try:
        attach_user_policies(iam_username)
        print("Permissions OK.\n")
    except Exception as e:
        _print_permissions_instructions(iam_username)
        sys.exit(1)
else:
    # Running as a role (e.g., SSO, assumed role) — skip auto-attach
    print("Running as IAM role — assuming permissions are in place.\n")

# ── S3 bucket ─────────────────────────────────────────────────────────────────
bucket = args.bucket or f"revin-paper-{account_id}-{region}"

def ensure_bucket(name: str):
    try:
        if region == "us-east-1":
            s3_client.create_bucket(Bucket=name)
        else:
            s3_client.create_bucket(
                Bucket=name,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
        print(f"Created S3 bucket: s3://{name}")
    except s3_client.exceptions.BucketAlreadyOwnedByYou:
        print(f"S3 bucket   : s3://{name} (existing)")
    except Exception as e:
        if "BucketAlreadyExists" in str(e):
            print(f"S3 bucket   : s3://{name} (existing)")
        else:
            raise

ensure_bucket(bucket)
s3_prefix     = "revin-paper"
checkpoint_s3 = f"s3://{bucket}/{s3_prefix}/checkpoints"
output_s3     = f"s3://{bucket}/{s3_prefix}/output"

# ── IAM role ──────────────────────────────────────────────────────────────────
ROLE_NAME = "RevINSageMakerRole"
TRUST_POLICY = json.dumps({
    "Version": "2012-10-17",
    "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "sagemaker.amazonaws.com"},
        "Action": "sts:AssumeRole",
    }]
})

def ensure_role(name: str) -> str:
    try:
        arn = iam_client.get_role(RoleName=name)["Role"]["Arn"]
        print(f"IAM role    : {arn} (existing)")
        return arn
    except iam_client.exceptions.NoSuchEntityException:
        pass

    print(f"Creating IAM role {name} …")
    arn = iam_client.create_role(
        RoleName=name,
        AssumeRolePolicyDocument=TRUST_POLICY,
        Description="SageMaker execution role for RevIN paper experiments",
    )["Role"]["Arn"]

    for policy in [
        "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess",
        "arn:aws:iam::aws:policy/AmazonS3FullAccess",
    ]:
        iam_client.attach_role_policy(RoleName=name, PolicyArn=policy)

    print("Waiting 15s for IAM role to propagate …")
    time.sleep(15)
    print(f"IAM role    : {arn} (created)")
    return arn

role_arn = args.role_arn or ensure_role(ROLE_NAME)

# ── package and upload source code ────────────────────────────────────────────
# SageMaker expects a gzipped tarball at a known S3 key.
# The container downloads it and runs sagemaker_entry.py automatically
# when we set the sagemaker_program / sagemaker_submit_directory hyperparameters.

SOURCE_FILES = [
    "sagemaker_entry.py",
    "main.py",
    "train.py",
    "data.py",
    "models.py",
    "norms.py",
    "revin.py",
    "figures.py",
]

src_dir = Path(__file__).parent
tarball_key = f"{s3_prefix}/source/sourcedir.tar.gz"

print("Packaging source code …")
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for fname in SOURCE_FILES:
        fpath = src_dir / fname
        if fpath.exists():
            tar.add(fpath, arcname=fname)
        else:
            print(f"  Warning: {fname} not found, skipping.")

buf.seek(0)
s3_client.upload_fileobj(buf, bucket, tarball_key)
source_s3_uri = f"s3://{bucket}/{tarball_key}"
print(f"Source code : {source_s3_uri}")

# ── DLC image URI ─────────────────────────────────────────────────────────────
# AWS Deep Learning Container for PyTorch 2.1 GPU training.
# Account 763104351884 hosts AWS-managed DLC images in every region.
dlc_image = (
    f"763104351884.dkr.ecr.{region}.amazonaws.com/"
    "pytorch-training:2.2.0-gpu-py310-cu121-ubuntu20.04-sagemaker-v1.9"
)

# ── job helpers ───────────────────────────────────────────────────────────────
use_spot      = not args.no_spot
max_wait_secs = int(args.max_wait_hrs * 3600)

def _base_hyperparameters(extra: dict | None = None) -> dict:
    hp = {
        "sagemaker_program":          "sagemaker_entry.py",
        "sagemaker_submit_directory": source_s3_uri,
        "sagemaker_region":           region,
        "epochs":                     str(args.epochs),
        "patience":                   str(args.patience),
        "batch_size":                 str(args.batch_size),
    }
    if extra:
        hp.update(extra)
    return hp

def _build_job_config(job_name: str, hyperparameters: dict) -> dict:
    return {
        "TrainingJobName": job_name,
        "AlgorithmSpecification": {
            "TrainingImage":     dlc_image,
            "TrainingInputMode": "File",
        },
        "RoleArn": role_arn,
        "OutputDataConfig": {"S3OutputPath": output_s3},
        "ResourceConfig": {
            "InstanceType":   args.instance_type,
            "InstanceCount":  1,
            "VolumeSizeInGB": 50,
        },
        "StoppingCondition": {
            "MaxRuntimeInSeconds": max_wait_secs,
            **({"MaxWaitTimeInSeconds": max_wait_secs} if use_spot else {}),
        },
        "CheckpointConfig": {
            "S3Uri":     checkpoint_s3,
            "LocalPath": "/opt/ml/checkpoints",
        },
        "EnableManagedSpotTraining": use_spot,
        "EnableNetworkIsolation":    False,
        "HyperParameters":           hyperparameters,
    }

def _submit(job_config: dict):
    name = job_config["TrainingJobName"]
    sm_client.create_training_job(**job_config)
    console_url = (
        f"https://{region}.console.aws.amazon.com/sagemaker/home"
        f"?region={region}#/jobs/{name}"
    )
    print(f"  Submitted  : {name}")
    print(f"  Console    : {console_url}")
    print(f"  Watch logs : aws logs tail /aws/sagemaker/TrainingJobs"
          f" --log-stream-name {name}/algo-1 --follow")

# ── build job plan ────────────────────────────────────────────────────────────
ts = int(time.time())

if args.parallel:
    TABLE1_DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ECL"]
    requested_tables = [t.strip() for t in args.tables.split(",")]
    job_configs = []
    if "1" in requested_tables:
        for ds in TABLE1_DATASETS:
            name = f"revin-t1-{ds.lower()}-{ts}"
            hp   = _base_hyperparameters({"tables": "1", "dataset_filter": ds})
            job_configs.append(_build_job_config(name, hp))
    other_tables = [t for t in requested_tables if t != "1"]
    if other_tables:
        name = f"revin-t{'-'.join(other_tables)}-{ts}"
        hp   = _base_hyperparameters({"tables": ",".join(other_tables)})
        job_configs.append(_build_job_config(name, hp))
else:
    name = f"revin-sweep-{ts}"
    hp   = _base_hyperparameters({"tables": args.tables})
    job_configs = [_build_job_config(name, hp)]

# ── dry run ───────────────────────────────────────────────────────────────────
if args.dry_run:
    print(f"\n── DRY RUN — {len(job_configs)} job(s) would be submitted ──")
    for jc in job_configs:
        print(f"\n  Job name : {jc['TrainingJobName']}")
        print(f"  Instance : {args.instance_type}  Spot: {use_spot}")
        print(f"  HParams  : { {k:v for k,v in jc['HyperParameters'].items() if k not in ('sagemaker_program','sagemaker_submit_directory','sagemaker_region')} }")
    print(f"\n  Image       : {dlc_image}")
    print(f"  Checkpoints : {checkpoint_s3}")
    print(f"  Output      : {output_s3}")
    print("\nRe-run without --dry-run to submit.")
    sys.exit(0)

# ── submit ────────────────────────────────────────────────────────────────────
print(f"\nSubmitting {len(job_configs)} job(s)…")
for jc in job_configs:
    _submit(jc)

print(f"\nDownload all results when done:")
print(f"  aws s3 sync {output_s3}/ ./results/")
