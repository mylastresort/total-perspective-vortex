#!/usr/bin/env bash
set -e

DEST="./data/MNE-eegbci-data/files/eegmmidb/1.0.0/"
# DEST="./dataset/"
S3_PATH="s3://physionet-open/eegmmidb/1.0.0/"
TMP_AWS_DIR="/tmp/awscli_tmp"

# Check if aws is already installed
if command -v aws &>/dev/null; then
    echo "[✓] aws CLI found: $(command -v aws)"
    AWS_CMD="aws"
else
    echo "[~] aws CLI not found. Installing temporarily to $TMP_AWS_DIR ..."
    mkdir -p "$TMP_AWS_DIR"

    echo "[~] Downloading AWS CLI installer..."
    curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "$TMP_AWS_DIR/awscliv2.zip"

    echo "[~] Unzipping..."
    unzip -q "$TMP_AWS_DIR/awscliv2.zip" -d "$TMP_AWS_DIR"

    echo "[~] Installing to $TMP_AWS_DIR/aws-install ..."
    "$TMP_AWS_DIR/aws/install" \
        --install-dir "$TMP_AWS_DIR/aws-install" \
        --bin-dir     "$TMP_AWS_DIR/aws-bin" \
        --update

    AWS_CMD="$TMP_AWS_DIR/aws-bin/aws"
    echo "[✓] Temporary aws CLI ready: $AWS_CMD"
fi

echo ""
echo "[~] Syncing dataset to: $DEST"
mkdir -p "$DEST"

"$AWS_CMD" s3 sync \
    --no-sign-request \
    "$S3_PATH" "$DEST"

echo ""
echo "[✓] Done! Dataset saved to: $(realpath "$DEST")"

# Cleanup temp install if we made one
if [[ -d "$TMP_AWS_DIR" ]]; then
    echo "[~] Cleaning up temporary AWS CLI..."
    rm -rf "$TMP_AWS_DIR"
fi