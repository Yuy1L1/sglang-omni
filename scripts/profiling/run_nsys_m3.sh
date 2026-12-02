#!/usr/bin/env bash
# Run one server command under Nsight Systems. The request profiler's M3
# start/stop endpoints delimit capture through cudaProfilerApi.
set -Eeuo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 /ssd2/path/report-prefix command [args ...]" >&2
  exit 2
fi

output_prefix="$1"
shift
case "$output_prefix" in
  /ssd2/*) ;;
  *)
    echo "ERROR: Nsight output must be under /ssd2 (got $output_prefix)" >&2
    exit 2
    ;;
esac

mkdir -p "$(dirname "$output_prefix")"
export SGLANG_OMNI_NSYS_CAPTURE=1
export SGLANG_OMNI_NSYS_CAPTURE_STAGE="${SGLANG_OMNI_NSYS_CAPTURE_STAGE:-thinker}"

exec nsys profile \
  --output "$output_prefix" \
  --force-overwrite=true \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --flush-on-cudaprofilerstop=true \
  --trace=cuda,nvtx,osrt,cublas,cudnn \
  --cuda-graph-trace=node \
  --sample=process-tree \
  --cpuctxsw=process-tree \
  --export=sqlite \
  "$@"
