#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# Default test type: 0 for all-gather, 1 for put signal
test_type=${1:-0}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd ${script_dir}/../../ && pwd)"
export PROJECT_ROOT=${project_root}
export LD_LIBRARY_PATH=${PROJECT_ROOT}/build/lib:$LD_LIBRARY_PATH

export ASCEND_SLOG_PRINT_TO_STDOUT=0
export SHMEM_UID_SESSION_ID=141.61.133.109:18899
export SHMEM_LOG_LEVEL=ERROR
export SHMEM_LOG_TO_STDOUT=1
cd ${PROJECT_ROOT}

echo "====== Launch Config ======"
echo "SHMEM_NODE_RANK   = $SHMEM_NODE_RANK"
echo "MASTER_IP         = tcp://$SHMEM_UID_SESSION_ID"
echo "==========================="

n_pes=8
g_npus=8
pids=()

LOG_DIR="log_20260508_crossPOD_${n_pes}p"
mkdir -p $LOG_DIR

for local_pe in $(seq 0 $((g_npus - 1))); do
    global_pe=$((SHMEM_NODE_RANK * g_npus + local_pe))
    echo "Launch PE ${global_pe} ..."

    LOG="${LOG_DIR}/mem_test_${n_pes}p_${global_pe}_node${SHMEM_NODE_RANK}.txt"
    ./build/bin/udma_crosspod_test ${n_pes} ${global_pe} tcp://${SHMEM_UID_SESSION_ID} ${g_npus} 0 0  $test_type > $LOG 2>&1 &
    pid=$!
    pids+=("$pid")
done

ret=0
for pid in ${pids[@]}; do
    wait $pid
    r=$?
    if [[ $r -ne 0 ]]; then
        ret=$r
    fi
    echo "wait $pid finished"
done
exit $ret
