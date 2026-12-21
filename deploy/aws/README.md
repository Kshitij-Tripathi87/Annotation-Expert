# Hosted staging deployment (single EC2 host)

`staging-single-host.yaml` is a cost-bounded CloudFormation template for demoing the hosted
multi-tenant API (`cvat_harness.server.asgi:app`) without a container build. It is a **staging**
topology: one EC2 instance runs the API under systemd with SQLite metadata and an in-memory
queue. The production topology (ECS Fargate, RDS PostgreSQL, SQS, S3, ECR) is described in
[`docs/deployment/AWS-CLOUD-TO-ONPREM.md`](../../docs/deployment/AWS-CLOUD-TO-ONPREM.md).

What the stack creates:

- An Ubuntu 24.04 EC2 host (default `m7i-flex.large`, 30 GB encrypted gp3) with SSM access
  (no SSH ingress) and a security group that only allows TCP 8080 from `AllowedCidr`.
- User data that clones `RepoUrl` at `Branch`, installs the package into a venv, writes
  `/opt/pvh-api.env` (mode 0600), and starts `pvh-api.service`.
- Optional EventBridge Scheduler auto-termination at `TerminateAt` (UTC `YYYY-MM-DDTHH:MM:SS`),
  which terminates the instance even if nobody deletes the stack.

## Deploy

Generate a bootstrap bearer token locally and deploy with only its SHA-256 digest. The
instance is administered through SSM Session Manager, so no SSH key is needed.

```bash
TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
DIGEST="$(python -c 'import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest())' "$TOKEN")"

aws cloudformation deploy \
  --region ap-south-1 \
  --stack-name cvat-harness-staging-api \
  --template-file deploy/aws/staging-single-host.yaml \
  --capabilities CAPABILITY_IAM \
  --parameter-overrides \
    VpcId=vpc-xxxxxxxx \
    SubnetId=subnet-xxxxxxxx \
    AllowedCidr="$(curl -s https://api.ipify.org)/32" \
    BootstrapTokenSha256="$DIGEST" \
    TerminateAt="$(date -u -d '+24 hours' +%Y-%m-%dT%H:%M:%S)"
```

Notes:

- The repository must be readable by the instance (`RepoUrl` is public or reachable). Pin
  `Branch` to the commit's branch before deploying; the template clones a single branch.
- `PVH_BOOTSTRAP_ROLE=admin` is set for the staging bootstrap principal. It is intended for
  smoke tests only; remove the bootstrap digest from `/opt/pvh-api.env` and restart for
  shared pilot use and issue per-user tokens through the hosted API instead.
- `PVH_QUEUE_BACKEND=memory` keeps run requests durable in SQLite but does not execute
  inference jobs. Wire `PVH_QUEUE_BACKEND=redis`/`sqs`, S3/RDS and a worker from the
  production blueprint for real jobs.
- If resource creation fails with `The security token included in the request is invalid`
  while your caller credentials work for direct API calls (seen with temporary `aws login`
  sessions), create a temporary CloudFormation service role trusted by
  `cloudformation.amazonaws.com`, grant it the stack permissions, and pass `--role-arn` to
  `aws cloudformation deploy`/`delete-stack`. Delete that role only after the stack is gone.

## Verify

```bash
IP="$(aws cloudformation describe-stacks --stack-name cvat-harness-staging-api \
  --query "Stacks[0].Outputs[?OutputKey=='PublicIp'].OutputValue" --output text)"
curl -s "http://$IP:8080/health"
curl -s "http://$IP:8080/ready"
curl -s -H "Authorization: Bearer $TOKEN" "http://$IP:8080/v1/me"
# Unauthenticated requests must be rejected.
curl -s -o /dev/null -w '%{http_code}\n' "http://$IP:8080/v1/me"   # expect 401
```

## Clean up

```bash
aws cloudformation delete-stack --region ap-south-1 --stack-name cvat-harness-staging-api
aws cloudformation wait stack-delete-complete --region ap-south-1 --stack-name cvat-harness-staging-api
```

The deadline schedule terminates the instance automatically, but the CloudFormation stack,
security group and IAM role remain until the stack is deleted.
