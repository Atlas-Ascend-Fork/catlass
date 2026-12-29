#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
tla_root="$(cd "${script_dir}/.." && pwd -P)"
dockerfile="${script_dir}/Dockerfile-Wheelbuild"

platform=""
tag=""
no_cache=0
pull=0

usage() {
  cat <<'EOF'
Usage: build_docker_image_wheelbuild.sh [options]

Build the CATLASS Python wheel-build image used by cibuildwheel.

Options:
  --platform PLATFORM  Docker target platform: linux/amd64 or linux/arm64
  --tag IMAGE          Output image tag (default: catlass-python-wheelbuild:<arch>)
  --no-cache           Disable Docker layer cache
  --pull               Always pull the base image
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --platform)
      [[ $# -ge 2 ]] || { echo "ERROR: --platform requires a value." >&2; exit 2; }
      platform="$2"
      shift 2
      ;;
    --tag)
      [[ $# -ge 2 ]] || { echo "ERROR: --tag requires a value." >&2; exit 2; }
      tag="$2"
      shift 2
      ;;
    --no-cache)
      no_cache=1
      shift
      ;;
    --pull)
      pull=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$dockerfile" ]]; then
  echo "ERROR: Dockerfile not found: $dockerfile" >&2
  exit 1
fi

case "${platform:-}" in
  "")
    case "$(uname -m)" in
      x86_64) platform="linux/amd64" ;;
      aarch64|arm64) platform="linux/arm64" ;;
      *)
        echo "ERROR: unsupported host architecture: $(uname -m); pass --platform explicitly." >&2
        exit 1
        ;;
    esac
    ;;
  linux/amd64|linux/arm64)
    ;;
  *)
    echo "ERROR: unsupported platform: $platform; use linux/amd64 or linux/arm64." >&2
    exit 2
    ;;
esac

case "$platform" in
  linux/amd64)
    arch="x86_64"
    base_image="quay.io/pypa/manylinux_2_28_x86_64"
    ;;
  linux/arm64)
    arch="aarch64"
    base_image="quay.io/pypa/manylinux_2_28_aarch64"
    ;;
esac

tag="${tag:-catlass-python-wheelbuild:${arch}}"

command -v docker >/dev/null 2>&1 || {
  echo "ERROR: docker is not installed or not in PATH." >&2
  exit 1
}

build_args=(
  --platform "$platform"
  --build-arg "BASE_IMAGE=$base_image"
)

if [[ -n "${PIP_INDEX_URL:-}" ]]; then
  build_args+=(--build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}")
fi
if [[ -n "${PIP_TRUSTED_HOST:-}" ]]; then
  build_args+=(--build-arg "PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST}")
fi
if [[ "$no_cache" -eq 1 ]]; then
  build_args+=(--no-cache)
fi
if [[ "$pull" -eq 1 ]]; then
  build_args+=(--pull)
fi

printf '%s\n' \
  "==> Dockerfile: $dockerfile" \
  "==> Platform:   $platform" \
  "==> Image tag:  $tag"

docker build "${build_args[@]}" -f "$dockerfile" -t "$tag" "$tla_root"

echo "==> Image build complete: $tag"
