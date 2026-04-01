/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_DEVICE_RDMA_BACKEND_H
#define SHMEMI_DEVICE_RDMA_BACKEND_H

#include "shmemi_device_rdma.h"

enum class ACLSHMEMAIVRDMABackend : uint32_t { ASCEND_C220 = 0 };

/**
 * @brief Fill WQE for RDMA operation
 *
 * @tparam B                     Backend type
 * @param remoteAddr             [in] Remote GM memory address to access
 * @param localAddr              [in] Local GM memory address to access
 * @param pe                     [in] PE number of the remote PE.
 * @param qpIdx                  [in] QP index in multi-QP scenario (default 0 for single QP)
 * @param opcode                 [in] rdma opcode in ACLSHMEMAIVOPCODE enum class
 * @param messageLen             [in] Message length in bytes
 * @param ubLocal64              [in] temporary UB local tensor of uint64_t used as workspace
 * @param ubLocal32              [in] temporary UB local tensor of uint32_t used as workspace
 * @param sync_id                [in] ID used to Sync S\MTE3 Event.
 * @param wqeAddr                [in] WQE address to fill
 * @param curHead                [in] Current head of WQE queue
 * @param ACLSHMEMmemInfoTable   [in] Memory info table GM address
 * @return uint32_t              [out] total size of WQE in bytes
 */
template<ACLSHMEMAIVRDMABackend B>
ACLSHMEM_DEVICE uint32_t aclshmemi_rdma_fill_wqe(__gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint32_t pe,
                                                 uint32_t qpIdx, ACLSHMEMAIVOPCODE opcode, uint64_t messageLen,
                                                 AscendC::LocalTensor<uint64_t>& ubLocal64,
                                                 AscendC::LocalTensor<uint32_t>& ubLocal32, uint32_t sync_id,
                                                 __gm__ uint8_t* wqeAddr, uint32_t curHead,
                                                 uint64_t ACLSHMEMmemInfoTable);

/**
 * @brief Fill WQE for RDMA operation
 *
 * @tparam B                     Backend type
 * @tparam Opcode                rdma opcode in ACLSHMEMAIVOPCODE enum class
 * @param remoteAddr             [in] Remote GM memory address to access
 * @param localAddr              [in] Local GM memory address to access
 * @param pe                     [in] PE number of the remote PE.
 * @param qpIdx                  [in] QP index in multi-QP scenario (default 0 for single QP)
 * @param opcode                 [in] rdma opcode in ACLSHMEMAIVOPCODE enum class
 * @param messageLen             [in] Message length in bytes
 * @param ubLocal64              [in] temporary UB local tensor of uint64_t used as workspace
 * @param ubLocal32              [in] temporary UB local tensor of uint32_t used as workspace
 * @param sync_id                [in] ID used to Sync S\MTE3 Event.
 * @param wqeAddr                [in] WQE address to fill
 * @param curHead                [in] Current head of WQE queue
 * @param ACLSHMEMmemInfoTable   [in] Memory info table GM address
 * @return uint32_t              [out] total size of WQE in bytes
 */
template<ACLSHMEMAIVRDMABackend B, ACLSHMEMAIVOPCODE Opcode>
ACLSHMEM_DEVICE uint32_t aclshmemi_rdma_fill_wqe(__gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint32_t pe,
                                                 uint32_t qpIdx, ACLSHMEMAIVOPCODE opcode, uint64_t messageLen,
                                                 AscendC::LocalTensor<uint64_t>& ubLocal64,
                                                 AscendC::LocalTensor<uint32_t>& ubLocal32, uint32_t sync_id,
                                                 __gm__ uint8_t* wqeAddr, uint32_t curHead,
                                                 uint64_t ACLSHMEMmemInfoTable);

/**
 * @brief Update GM memory with data from Local Tensor, then PipeBarrier<PIPE_MTE3>() and
 * Set/WaitFlag<AscendC::HardEvent::MTE3_S>(sync_id) will be called.
 *
 * @tparam T                     Can only be uint32_t and uint64_t
 * @param addr                   [in] GM memory address to update
 * @param ubLocal                [in] temporary UB local tensor of uint32_t or uint64_t used as workspace
 * @param size                   [in] size of data to update in bytes
 * @param sync_id                [in] ID used to Sync S\MTE3 Event.
 */
template<typename T>
ACLSHMEM_DEVICE void aclshmemi_rdma_update_gm_finalize(uint64_t addr, AscendC::LocalTensor<T>& ubLocal, uint32_t size,
                                                       uint32_t sync_id)
{
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(sync_id);
    AscendC::GlobalTensor<T> tmpGlobalTensor;
    tmpGlobalTensor.SetGlobalBuffer((__gm__ T*)addr);
    AscendC::DataCopyExtParams copyParams{1, size, 0, 0, 0};
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(sync_id);
    AscendC::DataCopyPad(tmpGlobalTensor, ubLocal, copyParams);
    AscendC::PipeBarrier<PIPE_MTE3>();
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(sync_id);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(sync_id);
}

template<ACLSHMEMAIVRDMABackend B>
ACLSHMEM_DEVICE void aclshmemi_roce_poll_cq_update_info(AscendC::LocalTensor<uint64_t>& ubLocal64,
                                                        AscendC::LocalTensor<uint32_t>& ubLocal32, uint32_t& curTail,
                                                        uint32_t& pe, uint32_t& qpIdx, uint32_t sync_id);

template<ACLSHMEMAIVRDMABackend B>
ACLSHMEM_DEVICE void aclshmemi_roce_poll_cq_update_info(AscendC::LocalTensor<uint64_t>& ubLocal64,
                                                        AscendC::LocalTensor<uint32_t>& ubLocal32, uint32_t& curTail,
                                                        uint32_t& pe, uint32_t& qpIdx, uint32_t sync_id);

template<ACLSHMEMAIVRDMABackend B>
ACLSHMEM_DEVICE void aclshmemi_rdma_post_send_update_info(AscendC::LocalTensor<uint64_t>& ubLocal64,
                                                          AscendC::LocalTensor<uint32_t>& ubLocal32, uint32_t& curHead,
                                                          __gm__ ACLSHMEMWQCtx*& qpCtxEntry, uint32_t sync_id);

/**
 * @brief RDMA Poll Completion Queue (CQ) function. Return status: 0 means success, non-zero means error.
 *
 * @param pe                     [in] PE number of the remote PE.
 * @param qpIdx                  [in] QP index in multi-QP scenario (default 0 for single QP)
 * @param idx                    [in] expect completion queue consumer index after polling
 * @param ubLocal64              [in] temporary UB local tensor of uint64_t used as workspace
 * @param ubLocal32              [in] temporary UB local tensor of uint32_t used as workspace
 * @param sync_id                [in] ID used to Sync S\MTE3 Event.
 */
template<ACLSHMEMAIVRDMABackend B>
ACLSHMEM_DEVICE uint32_t aclshmemi_roce_poll_cq(uint32_t pe, uint32_t qpIdx, uint32_t idx,
                                                AscendC::LocalTensor<uint64_t> ubLocal64,
                                                AscendC::LocalTensor<uint32_t> ubLocal32, uint32_t sync_id);

/**
 * @brief AIV direct RDMA helper function for post send, prepare WQE and ring doorbell.
 *
 * @param remoteAddr             [in] address in remote HBM
 * @param localAddr              [in] address in local HBM
 * @param pe                     [in] PE number of the remote PE.
 * @param qpIdx                  [in] QP index in multi-QP scenario (default 0 for single QP)
 * @param opcode                 [in] rdma opcode in ACLSHMEMAIVOPCODE enum class
 * @param messageLen             [in] message length in Bytes
 * @param ubLocal64              [in] temporary UB local tensor of uint64_t used as workspace
 * @param ubLocal32              [in] temporary UB local tensor of uint32_t used as workspace
 * @param sync_id                [in] ID used to Sync S\MTE3 Event.
 */
template<ACLSHMEMAIVRDMABackend B>
ACLSHMEM_DEVICE void aclshmemi_rdma_post_send(__gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint32_t pe,
                                              uint32_t qpIdx, ACLSHMEMAIVOPCODE opcode, uint64_t messageLen,
                                              AscendC::LocalTensor<uint64_t> ubLocal64,
                                              AscendC::LocalTensor<uint32_t> ubLocal32, uint32_t sync_id)
{
    __gm__ ACLSHMEMAIVRDMAInfo* RDMAInfo = aclshmemi_qp_info_fetch();

    uint32_t qpNum = RDMAInfo->qpNum;
    __gm__ ACLSHMEMWQCtx* qpCtxEntry =
        (__gm__ ACLSHMEMWQCtx*)(RDMAInfo->sqPtr + (pe * qpNum + qpIdx) * sizeof(ACLSHMEMWQCtx));
    auto ACLSHMEMmemInfoTable = RDMAInfo->memPtr;
    auto sqBaseAddr = qpCtxEntry->bufAddr;
    auto wqeSize = qpCtxEntry->wqeSize;
    auto curHardwareHeadAddr = qpCtxEntry->headAddr;
    dcci_cachelines((__gm__ uint8_t*)curHardwareHeadAddr, 8);
    uint32_t curHead = *(__gm__ uint32_t*)(curHardwareHeadAddr);
    auto curHardwareTailAddr = qpCtxEntry->tailAddr;
    auto depth = qpCtxEntry->depth;
    uint32_t wqeTotalSize = 0;

    // Poll CQ if send queue is full
    dcci_cachelines((__gm__ uint8_t*)curHardwareTailAddr, 8);
    if ((curHead + 10) % depth == (*(__gm__ uint32_t*)(curHardwareTailAddr)) % depth) {
        aclshmemi_roce_poll_cq<B>(pe, qpIdx, *(__gm__ uint32_t*)(curHardwareTailAddr) + ACLSHMEM_NUM_CQE_PER_POLL_CQ,
                                  ubLocal64, ubLocal32, sync_id);
    }

    __gm__ uint8_t* wqeAddr = (__gm__ uint8_t*)(sqBaseAddr + wqeSize * (curHead % depth));

    // Write WQE to HBM
    wqeTotalSize = aclshmemi_rdma_fill_wqe<B>(remoteAddr, localAddr, pe, qpIdx, opcode, messageLen, ubLocal64,
                                              ubLocal32, sync_id, wqeAddr, curHead, ACLSHMEMmemInfoTable);
    if (wqeTotalSize == 0) {
#ifdef ENABLE_ASCENDC_DUMP
        AscendC::PRINTF("Invalid Opcode %u for backend %u\n", (uint32_t)opcode, (uint32_t)B);
#endif // ENABLE_ASCENDC_DUMP
    }

    // WQE & SGE cache flush
    dcci_cachelines(wqeAddr, wqeTotalSize);
    curHead++;

    aclshmemi_rdma_post_send_update_info<B>(ubLocal64, ubLocal32, curHead, qpCtxEntry, sync_id);
}

/**
 * @brief AIV direct RDMA helper function for post send, prepare WQE and ring doorbell.
 * Compared to aclshmemi_rdma_post_send, it directly calls the underlying implementation through template parameters
 * without using switch, resulting in higher performance.
 *
 * @tparam B                     Backend type
 * @tparam Opcode                rdma opcode in ACLSHMEMAIVOPCODE enum class
 * @param remoteAddr             [in] address in remote HBM
 * @param localAddr              [in] address in local HBM
 * @param pe                     [in] PE number of the remote PE.
 * @param qpIdx                  [in] QP index in multi-QP scenario (default 0 for single QP)
 * @param opcode                 [in] rdma opcode in ACLSHMEMAIVOPCODE enum class
 * @param messageLen             [in] message length in Bytes
 * @param ubLocal64              [in] temporary UB local tensor of uint64_t used as workspace
 * @param ubLocal32              [in] temporary UB local tensor of uint32_t used as workspace
 * @param sync_id                [in] ID used to Sync S\MTE3 Event.
 */
template<ACLSHMEMAIVRDMABackend B, ACLSHMEMAIVOPCODE Opcode>
ACLSHMEM_DEVICE void aclshmemi_rdma_post_send(__gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint32_t pe,
                                              uint32_t qpIdx, ACLSHMEMAIVOPCODE opcode, uint64_t messageLen,
                                              AscendC::LocalTensor<uint64_t> ubLocal64,
                                              AscendC::LocalTensor<uint32_t> ubLocal32, uint32_t sync_id)
{
    __gm__ ACLSHMEMAIVRDMAInfo* RDMAInfo = aclshmemi_qp_info_fetch();

    uint32_t qpNum = RDMAInfo->qpNum;
    __gm__ ACLSHMEMWQCtx* qpCtxEntry =
        (__gm__ ACLSHMEMWQCtx*)(RDMAInfo->sqPtr + (pe * qpNum + qpIdx) * sizeof(ACLSHMEMWQCtx));
    auto ACLSHMEMmemInfoTable = RDMAInfo->memPtr;
    auto sqBaseAddr = qpCtxEntry->bufAddr;
    auto wqeSize = qpCtxEntry->wqeSize;
    auto curHardwareHeadAddr = qpCtxEntry->headAddr;
    dcci_cachelines((__gm__ uint8_t*)curHardwareHeadAddr, 8);
    uint32_t curHead = *(__gm__ uint32_t*)(curHardwareHeadAddr);
    auto curHardwareTailAddr = qpCtxEntry->tailAddr;
    auto depth = qpCtxEntry->depth;
    uint32_t wqeTotalSize = 0;

    // Poll CQ if send queue is full
    dcci_cachelines((__gm__ uint8_t*)curHardwareTailAddr, 8);
    if ((curHead + 10) % depth == (*(__gm__ uint32_t*)(curHardwareTailAddr)) % depth) {
        aclshmemi_roce_poll_cq<B>(pe, qpIdx, *(__gm__ uint32_t*)(curHardwareTailAddr) + ACLSHMEM_NUM_CQE_PER_POLL_CQ,
                                  ubLocal64, ubLocal32, sync_id);
    }

    __gm__ uint8_t* wqeAddr = (__gm__ uint8_t*)(sqBaseAddr + wqeSize * (curHead % depth));

    // Write WQE to HBM
    wqeTotalSize = aclshmemi_rdma_fill_wqe<B, Opcode>(remoteAddr, localAddr, pe, qpIdx, opcode, messageLen, ubLocal64,
                                                      ubLocal32, sync_id, wqeAddr, curHead, ACLSHMEMmemInfoTable);
    if (wqeTotalSize == 0) {
#ifdef ENABLE_ASCENDC_DUMP
        AscendC::PRINTF("Invalid Opcode %u for backend %u\n", (uint32_t)opcode, (uint32_t)B);
#endif // ENABLE_ASCENDC_DUMP
    }

    // WQE & SGE cache flush
    dcci_cachelines(wqeAddr, wqeTotalSize);
    curHead++;

    aclshmemi_rdma_post_send_update_info<B>(ubLocal64, ubLocal32, curHead, qpCtxEntry, sync_id);
}

/**
 * @brief Asynchronous RDMA Write function.
 *
 * @param destDmaAddr            [in] destination address in remote HBM
 * @param srcDmaAddr             [in] source address in local HBM
 * @param pe                     [in] PE number of the remote PE.
 * @param qpIdx                  [in] QP index in multi-QP scenario (default 0 for single QP)
 * @param messageLen             [in] message length in Bytes
 * @param ubLocal64              [in] temporary UB local tensor of uint64_t used as workspace
 * @param ubLocal32              [in] temporary UB local tensor of uint32_t used as workspace
 * @param sync_id                [in] ID used to Sync S\\MTE3 Event.
 */
template<typename T, ACLSHMEMAIVRDMABackend B>
ACLSHMEM_DEVICE void aclshmemi_roce_write(__gm__ T* destDmaAddr, __gm__ T* srcDmaAddr, uint32_t pe, uint32_t qpIdx,
                                          uint64_t messageLen, AscendC::LocalTensor<uint64_t> ubLocal64,
                                          AscendC::LocalTensor<uint32_t> ubLocal32, uint32_t sync_id)
{
    aclshmemi_rdma_post_send<B, ACLSHMEMAIVOPCODE::OP_RDMA_WRITE>(destDmaAddr, srcDmaAddr, pe, qpIdx,
                                                                  ACLSHMEMAIVOPCODE::OP_RDMA_WRITE, messageLen,
                                                                  ubLocal64, ubLocal32, sync_id);
}

/**
 * @brief Asynchronous RDMA READ function.
 *
 * @param destDmaAddr            [in] destination address in local HBM
 * @param srcDmaAddr             [in] source address in remote HBM
 * @param pe                     [in] PE number of the remote PE.
 * @param qpIdx                  [in] QP index in multi-QP scenario (default 0 for single QP)
 * @param messageLen             [in] message length in Bytes
 * @param ubLocal64              [in] temporary UB local tensor of uint64_t used as workspace
 * @param ubLocal32              [in] temporary UB local tensor of uint32_t used as workspace
 * @param sync_id                [in] ID used to Sync S\\MTE3 Event.
 */
template<typename T, ACLSHMEMAIVRDMABackend B>
ACLSHMEM_DEVICE void aclshmemi_roce_read(__gm__ T* destDmaAddr, __gm__ T* srcDmaAddr, uint32_t pe, uint32_t qpIdx,
                                         uint64_t messageLen, AscendC::LocalTensor<uint64_t> ubLocal64,
                                         AscendC::LocalTensor<uint32_t> ubLocal32, uint32_t sync_id)
{
    // READ semantics require swapping the positions of destDmaAddr and srcDmaAddr here
    aclshmemi_rdma_post_send<B, ACLSHMEMAIVOPCODE::OP_RDMA_READ>(
        srcDmaAddr, destDmaAddr, pe, qpIdx, ACLSHMEMAIVOPCODE::OP_RDMA_READ, messageLen, ubLocal64, ubLocal32, sync_id);
}

#endif // SHMEMI_DEVICE_RDMA_BACKEND_H