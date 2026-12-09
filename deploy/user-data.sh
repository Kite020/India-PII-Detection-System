#!/bin/bash
# EC2 user-data for Amazon Linux 2023 / Ubuntu 22.04+. Upload the project zip to S3 first, or git clone it.
# Edit the three variables below, then paste into "Advanced details > User data" when launching the instance.
set -euxo pipefail
CODE_ZIP_S3="s3://REPLACE-ARTIFACT-BUCKET/macie-pp.zip"
APP_USER_PASSWORD="REPLACE-ME"
S3_PREFIX_NOTE="attach an IAM instance profile built from deploy/iam-policy.json"

if command -v dnf >/dev/null; then dnf install -y python3 python3-pip nginx unzip awscli
else apt-get update && apt-get install -y python3 python3-venv python3-pip nginx unzip awscli; fi

id macie >/dev/null 2>&1 || useradd -r -m -d /opt/macie-pp macie
mkdir -p /var/lib/macie-pp && chown macie:macie /var/lib/macie-pp
aws s3 cp "$CODE_ZIP_S3" /tmp/macie-pp.zip
unzip -o /tmp/macie-pp.zip -d /opt/ && chown -R macie:macie /opt/macie-pp
sudo -u macie bash -c 'cd /opt/macie-pp && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt'

cp /opt/macie-pp/deploy/.env.example /etc/macie-pp.env
sed -i "s/^APP_PASSWORD=.*/APP_PASSWORD=${APP_USER_PASSWORD}/; s/^SECRET_KEY=.*/SECRET_KEY=$(openssl rand -hex 32)/" /etc/macie-pp.env
chmod 600 /etc/macie-pp.env
cp /opt/macie-pp/deploy/macie-pp.service /etc/systemd/system/
cp /opt/macie-pp/deploy/nginx.conf /etc/nginx/conf.d/macie-pp.conf
rm -f /etc/nginx/sites-enabled/default
systemctl daemon-reload && systemctl enable --now macie-pp nginx
