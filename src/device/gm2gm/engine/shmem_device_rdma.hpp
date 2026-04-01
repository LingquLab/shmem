/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEM_DEVICE_RDMA_HPP
#define SHMEM_DEVICE_RDMA_HPP

#include "kernel_operator.h"
#include "device/shmem_def.h"
#include "shmemi_device_rdma.h"
#include "shmem_device_rdma_backend.h"
#include "shmem_device_rdma_backend_ascend_c220.hpp"

ACLSHMEM_DEVICE __gm__ ACLSHMEMAIVRDMAInfo* aclshmemi_qp_info_fetch()
{
    __gm__ ACLSHMEMAIVRDMAInfo* RDMAInfo = (__gm__ ACLSHMEMAIVRDMAInfo*)(aclshmemi_get_qp_info_address(0));
    return RDMAInfo;
}

ACLSHMEM_DEVICE uint32_t aclshmemi_roce_poll_cq(uint32_t pe, uint32_t qpIdx, uint32_t idx,
                                                AscendC::LocalTensor<uint64_t> ubLocal64,
                                                AscendC::LocalTensor<uint32_t> ubLocal32, uint32_t sync_id)
{
#if defined(__DAV_C220_VEC__) || defined(__DVA_C220_CUBE__)
    return aclshmemi_roce_poll_cq<ACLSHMEMAIVRDMABackend::ASCEND_C220>(pe, qpIdx, idx, ubLocal64, ubLocal32, sync_id);
#else
#ifdef ENABLE_ASCENDC_DUMP
    AscendC::PRINTF("aclshmemi_roce_poll_cq: not support Ascend950 and later generations.\n");
#endif // ENABLE_ASCENDC_DUMP
    return 1;
#endif // __DAV_C220_VEC__ || __DVA_C220_CUBE__
}

ACLSHMEM_DEVICE void aclshmemi_roce_poll_cq_update_info(AscendC::LocalTensor<uint64_t>& ubLocal64,
                                                        AscendC::LocalTensor<uint32_t>& ubLocal32, uint32_t& curTail,
                                                        uint32_t& pe, uint32_t& qpIdx, uint32_t sync_id)
{
#if defined(__DAV_C220_VEC__) || defined(__DVA_C220_CUBE__)
    aclshmemi_roce_poll_cq_update_info<ACLSHMEMAIVRDMABackend::ASCEND_C220>(ubLocal64, ubLocal32, curTail, pe, qpIdx,
                                                                            sync_id);
#else
#ifdef ENABLE_ASCENDC_DUMP
    AscendC::PRINTF("aclshmemi_roce_poll_cq_update_info: not support Ascend950 and later generations.\n");
#endif // ENABLE_ASCENDC_DUMP
#endif // __DAV_C220_VEC__ || __DVA_C220_CUBE__
}

ACLSHMEM_DEVICE void aclshmemi_rdma_post_send(__gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint32_t pe,
                                              uint32_t qpIdx, ACLSHMEMAIVOPCODE opcode, uint64_t messageLen,
                                              AscendC::LocalTensor<uint64_t> ubLocal64,
                                              AscendC::LocalTensor<uint32_t> ubLocal32, uint32_t sync_id)
{
#if defined(__DAV_C220_VEC__) || defined(__DVA_C220_CUBE__)
    aclshmemi_rdma_post_send<ACLSHMEMAIVRDMABackend::ASCEND_C220>(remoteAddr, localAddr, pe, qpIdx, opcode, messageLen,
                                                                  ubLocal64, ubLocal32, sync_id);
#else
#ifdef ENABLE_ASCENDC_DUMP
    AscendC::PRINTF("aclshmemi_rdma_post_send: not support Ascend950 and later generations.\n");
#endif // ENABLE_ASCENDC_DUMP
#endif // __DAV_C220_VEC__ || __DVA_C220_CUBE__
}

ACLSHMEM_DEVICE void aclshmemi_rdma_post_send_update_info(AscendC::LocalTensor<uint64_t>& ubLocal64,
                                                          AscendC::LocalTensor<uint32_t>& ubLocal32, uint32_t& curHead,
                                                          __gm__ ACLSHMEMWQCtx*& qpCtxEntry, uint32_t sync_id)
{
#if defined(__DAV_C220_VEC__) || defined(__DVA_C220_CUBE__)
    aclshmemi_rdma_post_send_update_info<ACLSHMEMAIVRDMABackend::ASCEND_C220>(ubLocal64, ubLocal32, curHead, qpCtxEntry,
                                                                              sync_id);
#else
#ifdef ENABLE_ASCENDC_DUMP
    AscendC::PRINTF("aclshmemi_rdma_post_send_update_info: not support Ascend950 and later generations.\n");
#endif // ENABLE_ASCENDC_DUMP
#endif // __DAV_C220_VEC__ || __DVA_C220_CUBE__
}

template<typename T>
ACLSHMEM_DEVICE void aclshmemi_roce_write(__gm__ T* destDmaAddr, __gm__ T* srcDmaAddr, uint32_t pe, uint32_t qpIdx,
                                          uint64_t messageLen, AscendC::LocalTensor<uint64_t> ubLocal64,
                                          AscendC::LocalTensor<uint32_t> ubLocal32, uint32_t sync_id)
{
#if defined(__DAV_C220_VEC__) || defined(__DVA_C220_CUBE__)
    aclshmemi_roce_write<T, ACLSHMEMAIVRDMABackend::ASCEND_C220>(destDmaAddr, srcDmaAddr, pe, qpIdx, messageLen,
                                                                 ubLocal64, ubLocal32, sync_id);
#else
#ifdef ENABLE_ASCENDC_DUMP
    AscendC::PRINTF("aclshmemi_roce_write: not support Ascend950 and later generations.\n");
#endif // ENABLE_ASCENDC_DUMP
#endif // __DAV_C220_VEC__ || __DVA_C220_CUBE__
}

template<typename T>
ACLSHMEM_DEVICE void aclshmemi_roce_read(__gm__ T* destDmaAddr, __gm__ T* srcDmaAddr, uint32_t pe, uint32_t qpIdx,
                                         uint64_t messageLen, AscendC::LocalTensor<uint64_t> ubLocal64,
                                         AscendC::LocalTensor<uint32_t> ubLocal32, uint32_t sync_id)
{
#if defined(__DAV_C220_VEC__) || defined(__DVA_C220_CUBE__)
    aclshmemi_roce_read<T, ACLSHMEMAIVRDMABackend::ASCEND_C220>(destDmaAddr, srcDmaAddr, pe, qpIdx, messageLen,
                                                                ubLocal64, ubLocal32, sync_id);
#else
#ifdef ENABLE_ASCENDC_DUMP
    AscendC::PRINTF("aclshmemi_roce_read: not support Ascend950 and later generations.\n");
#endif // ENABLE_ASCENDC_DUMP
#endif // __DAV_C220_VEC__ || __DVA_C220_CUBE__
}

ACLSHMEM_DEVICE void aclshmemi_roce_quiet(uint32_t pe, uint32_t qpIdx, AscendC::LocalTensor<uint64_t> ubLocal64,
                                          AscendC::LocalTensor<uint32_t> ubLocal32, uint32_t sync_id)
{
    __gm__ ACLSHMEMAIVRDMAInfo* RDMAInfo = aclshmemi_qp_info_fetch();

    uint32_t qpNum = RDMAInfo->qpNum;
    __gm__ ACLSHMEMWQCtx* qpCtxEntry =
        (__gm__ ACLSHMEMWQCtx*)(RDMAInfo->sqPtr + (pe * qpNum + qpIdx) * sizeof(ACLSHMEMWQCtx));
    auto curHardwareHeadAddr = qpCtxEntry->headAddr;
    dcci_cachelines((__gm__ uint8_t*)curHardwareHeadAddr, 8);
    uint32_t curHead = *(__gm__ uint32_t*)(curHardwareHeadAddr);
    aclshmemi_roce_poll_cq(pe, qpIdx, curHead, ubLocal64, ubLocal32, sync_id);
}

ACLSHMEM_DEVICE void aclshmemi_roce_qpinfo_test(__gm__ uint8_t* gva, uint32_t pe, uint32_t qpIdx)
{
    __gm__ ACLSHMEMAIVRDMAInfo* RDMAInfo = aclshmemi_qp_info_fetch();

    *(__gm__ uint64_t*)(gva) = (uint64_t)RDMAInfo;
    uint32_t qpNum = RDMAInfo->qpNum;
    *(__gm__ uint64_t*)(gva + 8) = (uint64_t)qpNum;
    __gm__ ACLSHMEMWQCtx* qpCtxEntry =
        (__gm__ ACLSHMEMWQCtx*)(RDMAInfo->sqPtr + (pe * qpNum + qpIdx) * sizeof(ACLSHMEMWQCtx));
    *(__gm__ uint64_t*)(gva + 16) = (uint64_t)qpCtxEntry;
    auto ACLSHMEMmemInfoTable = RDMAInfo->memPtr;
    *(__gm__ uint64_t*)(gva + 24) = (uint64_t)ACLSHMEMmemInfoTable;
    auto sqBaseAddr = qpCtxEntry->bufAddr;
    *(__gm__ uint64_t*)(gva + 32) = (uint64_t)sqBaseAddr;
    auto wqeSize = qpCtxEntry->wqeSize;
    *(__gm__ uint64_t*)(gva + 40) = (uint64_t)wqeSize;
    auto curHardwareHeadAddr = qpCtxEntry->headAddr;
    *(__gm__ uint64_t*)(gva + 48) = (uint64_t)curHardwareHeadAddr;
    dcci_cachelines((__gm__ uint8_t*)curHardwareHeadAddr, 8);
    uint32_t curHead = *(__gm__ uint32_t*)(curHardwareHeadAddr);
    *(__gm__ uint64_t*)(gva + 56) = (uint64_t)curHead;
    auto curHardwareTailAddr = qpCtxEntry->tailAddr;
    *(__gm__ uint64_t*)(gva + 64) = (uint64_t)curHardwareTailAddr;
    auto depth = qpCtxEntry->depth;
    *(__gm__ uint64_t*)(gva + 72) = (uint64_t)depth;
    *(__gm__ uint64_t*)(gva + 80) = (uint64_t)(qpCtxEntry->sl);
    auto shift = 15;
    AscendC::PipeBarrier<PIPE_ALL>();

    // Write WQE to HBM
    __gm__ uint8_t* wqeAddr = (__gm__ uint8_t*)(sqBaseAddr + wqeSize * (curHead % depth));
    __gm__ ACLSHMEMmemInfo* remoteMemInfo =
        (__gm__ ACLSHMEMmemInfo*)(ACLSHMEMmemInfoTable + sizeof(ACLSHMEMmemInfo) * pe);
    *(__gm__ uint64_t*)(gva + 88) = (uint64_t)(remoteMemInfo->rkey);

    // Write SGE to HBM
    __gm__ ACLSHMEMmemInfo* localMemInfo =
        (__gm__ ACLSHMEMmemInfo*)(ACLSHMEMmemInfoTable + sizeof(ACLSHMEMmemInfo) * aclshmemi_get_my_pe());
    *(__gm__ uint64_t*)(gva + 96) = (uint64_t)(localMemInfo->lkey);
    ; // lkey

    __gm__ uint64_t* doorBellAddr = (__gm__ uint64_t*)(qpCtxEntry->dbAddr);
    *(__gm__ uint64_t*)(gva + 104) = (uint64_t)doorBellAddr;
    *(__gm__ uint64_t*)(gva + 112) = (uint64_t)gva;
    AscendC::PipeBarrier<PIPE_ALL>();
}

template<typename T>
ACLSHMEM_DEVICE void aclshmemi_roce_pollcq_test(__gm__ T* srcDmaAddr, __gm__ T* destDmaAddr, uint32_t pe,
                                                uint32_t qpIdx, uint64_t messageLen,
                                                AscendC::LocalTensor<uint64_t> ubLocal64,
                                                AscendC::LocalTensor<uint32_t> ubLocal32, __gm__ uint8_t* gva,
                                                uint32_t sync_id)
{
    aclshmemi_rdma_post_send(destDmaAddr, srcDmaAddr, pe, qpIdx, ACLSHMEMAIVOPCODE::OP_RDMA_WRITE, messageLen,
                             ubLocal64, ubLocal32, sync_id);
    uint32_t idx = 1;
    __gm__ ACLSHMEMAIVRDMAInfo* RDMAInfo = aclshmemi_qp_info_fetch();

    uint32_t qpNum = RDMAInfo->qpNum;
    __gm__ ACLSHMEMCQCtx* cqCtxEntry =
        (__gm__ ACLSHMEMCQCtx*)(RDMAInfo->scqPtr + (pe * qpNum + qpIdx) * sizeof(ACLSHMEMCQCtx));
    *(__gm__ uint64_t*)(gva) = (uint64_t)cqCtxEntry;
    auto cqBaseAddr = cqCtxEntry->bufAddr;
    auto cqeSize = cqCtxEntry->cqeSize;
    auto depth = cqCtxEntry->depth;
    *(__gm__ uint64_t*)(gva + 8) = (uint64_t)cqBaseAddr;
    *(__gm__ uint64_t*)(gva + 16) = (uint64_t)cqeSize;
    *(__gm__ uint64_t*)(gva + 24) = (uint64_t)depth;
    auto curHardwareTailAddr = cqCtxEntry->tailAddr;
    *(__gm__ uint64_t*)(gva + 32) = (uint64_t)curHardwareTailAddr;
    dcci_cachelines((__gm__ uint8_t*)curHardwareTailAddr, 8);
    uint32_t curTail = *(__gm__ uint32_t*)(curHardwareTailAddr);
    *(__gm__ uint64_t*)(gva + 40) = (uint64_t)curTail;

    AscendC::DataCopyExtParams copyParamsTail{1, 1 * sizeof(uint32_t), 0, 0, 0};

    __gm__ ACLSHMEMcqeCtx* cqeAddr = (__gm__ ACLSHMEMcqeCtx*)(cqBaseAddr + cqeSize * (curTail & (depth - 1)));
    uint32_t cqeByte4 = *(__gm__ uint32_t*)cqeAddr;
    while (!(cqeByte4 & (1 << 7))) {
        int64_t tmp = AscendC::GetSystemCycle();
        dcci_cachelines((__gm__ uint8_t*)cqeAddr, 32);
        cqeByte4 = *(__gm__ uint32_t*)cqeAddr;
    }
    *(__gm__ uint64_t*)(gva + 56) = (uint64_t)(cqeAddr->byte4);
    *(__gm__ uint64_t*)(gva + 64) = (uint64_t)(cqeAddr->immtdata);
    *(__gm__ uint64_t*)(gva + 72) = (uint64_t)(cqeAddr->byte12);
    *(__gm__ uint64_t*)(gva + 80) = (uint64_t)(cqeAddr->byte16);
    *(__gm__ uint64_t*)(gva + 88) = (uint64_t)(cqeAddr->byteCnt);
    *(__gm__ uint64_t*)(gva + 96) = (uint64_t)(cqeAddr->smac);
    curTail++;
    // Process each CQE, and update WQ tail
    uint32_t wqn = cqeAddr->byte16 & 0xFFFFFF;
    __gm__ ACLSHMEMWQCtx* wqCtxEntry =
        (__gm__ ACLSHMEMWQCtx*)(RDMAInfo->sqPtr + (pe * qpNum + qpIdx) * sizeof(ACLSHMEMWQCtx));
    *(__gm__ uint64_t*)(gva + 104) = (uint64_t)(wqCtxEntry->wqn == wqn);
    auto curWQTailAddr = wqCtxEntry->tailAddr;
    dcci_cachelines((__gm__ uint8_t*)curWQTailAddr, 8);
    uint32_t curWQTail = *(__gm__ uint32_t*)(curWQTailAddr);
    ubLocal32.SetValue(0, curWQTail + 1);
    AscendC::GlobalTensor<uint32_t> WQTailGlobalTensor;
    WQTailGlobalTensor.SetGlobalBuffer((__gm__ uint32_t*)curWQTailAddr);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyPad(WQTailGlobalTensor, ubLocal32, copyParamsTail);
    AscendC::PipeBarrier<PIPE_ALL>();
    dcci_cachelines((__gm__ uint8_t*)curWQTailAddr, 8);

    // Check CQE status
    uint32_t status = (cqeAddr->byte4 >> 8) & 0xFF;
    *(__gm__ uint64_t*)(gva + 112) = status;
    if (status) {
        return;
    }

    // Update tail
    ubLocal32.SetValue(0, (uint32_t)curTail);
    AscendC::GlobalTensor<uint32_t> TailGlobalTensor;
    TailGlobalTensor.SetGlobalBuffer((__gm__ uint32_t*)curHardwareTailAddr);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyPad(TailGlobalTensor, ubLocal32, copyParamsTail);
    AscendC::PipeBarrier<PIPE_ALL>();
    dcci_cachelines((__gm__ uint8_t*)curHardwareTailAddr, 8);

    // Ring CQ Doorbell
    auto cqDBAddr = cqCtxEntry->dbAddr;
    ubLocal32.SetValue(0, (uint32_t)(curTail & 0xFFFFFF));
    AscendC::GlobalTensor<uint32_t> CQDBGlobalTensor;
    CQDBGlobalTensor.SetGlobalBuffer((__gm__ uint32_t*)cqDBAddr);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyPad(CQDBGlobalTensor, ubLocal32, copyParamsTail);
    AscendC::PipeBarrier<PIPE_ALL>();
    dcci_cachelines((__gm__ uint8_t*)cqDBAddr, 8);
}

ACLSHMEM_DEVICE __gm__ void* aclshmem_roce_ptr(__gm__ void* ptr, int pe)
{
    // Get Global State
    __gm__ aclshmem_device_host_state_t* device_state = aclshmemi_get_state();

    // Back to root address
    uint64_t offset = reinterpret_cast<uint64_t>(ptr) - reinterpret_cast<uint64_t>(device_state->heap_base);
    uint64_t remote_ptr = reinterpret_cast<uint64_t>(device_state->p2p_device_heap_base[pe]) + offset;

    return reinterpret_cast<__gm__ void*>(remote_ptr);
}

template<typename T>
ACLSHMEM_DEVICE void aclshmemx_roce_get_nbi(__gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe)
{
    __gm__ aclshmem_device_host_state_t* device_state = aclshmemi_get_state();
    uint32_t sync_id = device_state->rdma_config.sync_id;
    auto ptr = aclshmem_ptr(src, pe);
    AscendC::LocalTensor<uint32_t> ub_tensor_32;
    ub_tensor_32.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_32.address_.bufferAddr = reinterpret_cast<uint64_t>(buf);
    ub_tensor_32.address_.dataLen = UB_ALIGN_SIZE;
    AscendC::LocalTensor<uint64_t> ub_tensor_64;
    ub_tensor_64.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_64.address_.bufferAddr = reinterpret_cast<uint64_t>(buf) + UB_ALIGN_SIZE;
    ub_tensor_64.address_.dataLen = UB_ALIGN_SIZE;
    aclshmemi_roce_read((__gm__ uint8_t*)dst, (__gm__ uint8_t*)ptr, pe, 0, elem_size * sizeof(T), ub_tensor_64,
                        ub_tensor_32, sync_id);
}

template<typename T>
ACLSHMEM_DEVICE void aclshmemx_roce_get_nbi(__gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe,
                                            uint32_t sync_id)
{
    auto ptr = aclshmem_ptr(src, pe);
    AscendC::LocalTensor<uint32_t> ub_tensor_32;
    ub_tensor_32.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_32.address_.bufferAddr = reinterpret_cast<uint64_t>(buf);
    ub_tensor_32.address_.dataLen = UB_ALIGN_SIZE;
    AscendC::LocalTensor<uint64_t> ub_tensor_64;
    ub_tensor_64.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_64.address_.bufferAddr = reinterpret_cast<uint64_t>(buf) + UB_ALIGN_SIZE;
    ub_tensor_64.address_.dataLen = UB_ALIGN_SIZE;
    aclshmemi_roce_read((__gm__ uint8_t*)dst, (__gm__ uint8_t*)ptr, pe, 0, elem_size * sizeof(T), ub_tensor_64,
                        ub_tensor_32, sync_id);
}

template<typename T>
ACLSHMEM_DEVICE void aclshmemx_roce_get_nbi(AscendC::GlobalTensor<T> dst, AscendC::GlobalTensor<T> src,
                                            AscendC::LocalTensor<T> buf, uint32_t elem_size, int pe)
{
    __gm__ aclshmem_device_host_state_t* device_state = aclshmemi_get_state();
    uint32_t sync_id = device_state->rdma_config.sync_id;
    auto ptr = aclshmem_ptr((__gm__ void*)src.GetPhyAddr(), pe);
    AscendC::LocalTensor<uint32_t> ub_tensor_32;
    ub_tensor_32.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_32.address_.bufferAddr = reinterpret_cast<uint64_t>(buf.GetPhyAddr());
    ub_tensor_32.address_.dataLen = UB_ALIGN_SIZE;
    AscendC::LocalTensor<uint64_t> ub_tensor_64;
    ub_tensor_64.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_64.address_.bufferAddr = reinterpret_cast<uint64_t>(buf.GetPhyAddr()) + UB_ALIGN_SIZE;
    ub_tensor_64.address_.dataLen = UB_ALIGN_SIZE;
    aclshmemi_roce_read((__gm__ uint8_t*)dst.GetPhyAddr(), (__gm__ uint8_t*)ptr, pe, 0, elem_size * sizeof(T),
                        ub_tensor_64, ub_tensor_32, sync_id);
}

template<typename T>
ACLSHMEM_DEVICE void aclshmemx_roce_get_nbi(AscendC::GlobalTensor<T> dst, AscendC::GlobalTensor<T> src,
                                            AscendC::LocalTensor<T> buf, uint32_t elem_size, int pe, uint32_t sync_id)
{
    auto ptr = aclshmem_ptr((__gm__ void*)src.GetPhyAddr(), pe);
    AscendC::LocalTensor<uint32_t> ub_tensor_32;
    ub_tensor_32.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_32.address_.bufferAddr = reinterpret_cast<uint64_t>(buf.GetPhyAddr());
    ub_tensor_32.address_.dataLen = UB_ALIGN_SIZE;
    AscendC::LocalTensor<uint64_t> ub_tensor_64;
    ub_tensor_64.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_64.address_.bufferAddr = reinterpret_cast<uint64_t>(buf.GetPhyAddr()) + UB_ALIGN_SIZE;
    ub_tensor_64.address_.dataLen = UB_ALIGN_SIZE;
    aclshmemi_roce_read((__gm__ uint8_t*)dst.GetPhyAddr(), (__gm__ uint8_t*)ptr, pe, 0, elem_size * sizeof(T),
                        ub_tensor_64, ub_tensor_32, sync_id);
}

template<typename T>
ACLSHMEM_DEVICE void aclshmemx_roce_put_nbi(__gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe)
{
    __gm__ aclshmem_device_host_state_t* device_state = aclshmemi_get_state();
    uint32_t sync_id = device_state->rdma_config.sync_id;
    auto ptr = aclshmem_ptr(dst, pe);
    AscendC::LocalTensor<uint32_t> ub_tensor_32;
    ub_tensor_32.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_32.address_.bufferAddr = reinterpret_cast<uint64_t>(buf);
    ub_tensor_32.address_.dataLen = UB_ALIGN_SIZE;
    AscendC::LocalTensor<uint64_t> ub_tensor_64;
    ub_tensor_64.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_64.address_.bufferAddr = reinterpret_cast<uint64_t>(buf) + UB_ALIGN_SIZE;
    ub_tensor_64.address_.dataLen = UB_ALIGN_SIZE;
    aclshmemi_roce_write((__gm__ uint8_t*)ptr, (__gm__ uint8_t*)src, pe, 0, elem_size * sizeof(T), ub_tensor_64,
                         ub_tensor_32, sync_id);
}

template<typename T>
ACLSHMEM_DEVICE void aclshmemx_roce_put_nbi(__gm__ T* dst, __gm__ T* src, __ubuf__ T* buf, uint32_t elem_size, int pe,
                                            uint32_t sync_id)
{
    auto ptr = aclshmem_ptr(dst, pe);
    AscendC::LocalTensor<uint32_t> ub_tensor_32;
    ub_tensor_32.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_32.address_.bufferAddr = reinterpret_cast<uint64_t>(buf);
    ub_tensor_32.address_.dataLen = UB_ALIGN_SIZE;
    AscendC::LocalTensor<uint64_t> ub_tensor_64;
    ub_tensor_64.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_64.address_.bufferAddr = reinterpret_cast<uint64_t>(buf) + UB_ALIGN_SIZE;
    ub_tensor_64.address_.dataLen = UB_ALIGN_SIZE;
    aclshmemi_roce_write((__gm__ uint8_t*)ptr, (__gm__ uint8_t*)src, pe, 0, elem_size * sizeof(T), ub_tensor_64,
                         ub_tensor_32, sync_id);
}

template<typename T>
ACLSHMEM_DEVICE void aclshmemx_roce_put_nbi(AscendC::GlobalTensor<T> dst, AscendC::GlobalTensor<T> src,
                                            AscendC::LocalTensor<T> buf, uint32_t elem_size, int pe)
{
    __gm__ aclshmem_device_host_state_t* device_state = aclshmemi_get_state();
    uint32_t sync_id = device_state->rdma_config.sync_id;
    auto ptr = aclshmem_ptr((__gm__ void*)dst.GetPhyAddr(), pe);
    AscendC::LocalTensor<uint32_t> ub_tensor_32;
    ub_tensor_32.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_32.address_.bufferAddr = reinterpret_cast<uint64_t>(buf.GetPhyAddr());
    ub_tensor_32.address_.dataLen = UB_ALIGN_SIZE;
    AscendC::LocalTensor<uint64_t> ub_tensor_64;
    ub_tensor_64.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_64.address_.bufferAddr = reinterpret_cast<uint64_t>(buf.GetPhyAddr()) + UB_ALIGN_SIZE;
    ub_tensor_64.address_.dataLen = UB_ALIGN_SIZE;
    aclshmemi_roce_write((__gm__ uint8_t*)ptr, (__gm__ uint8_t*)(src.GetPhyAddr()), pe, 0, elem_size * sizeof(T),
                         ub_tensor_64, ub_tensor_32, sync_id);
}

template<typename T>
ACLSHMEM_DEVICE void aclshmemx_roce_put_nbi(AscendC::GlobalTensor<T> dst, AscendC::GlobalTensor<T> src,
                                            AscendC::LocalTensor<T> buf, uint32_t elem_size, int pe, uint32_t sync_id)
{
    auto ptr = aclshmem_ptr((__gm__ void*)dst.GetPhyAddr(), pe);
    AscendC::LocalTensor<uint32_t> ub_tensor_32;
    ub_tensor_32.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_32.address_.bufferAddr = reinterpret_cast<uint64_t>(buf.GetPhyAddr());
    ub_tensor_32.address_.dataLen = UB_ALIGN_SIZE;
    AscendC::LocalTensor<uint64_t> ub_tensor_64;
    ub_tensor_64.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_64.address_.bufferAddr = reinterpret_cast<uint64_t>(buf.GetPhyAddr()) + UB_ALIGN_SIZE;
    ub_tensor_64.address_.dataLen = UB_ALIGN_SIZE;
    aclshmemi_roce_write((__gm__ uint8_t*)ptr, (__gm__ uint8_t*)(src.GetPhyAddr()), pe, 0, elem_size * sizeof(T),
                         ub_tensor_64, ub_tensor_32, sync_id);
}

template<typename T>
ACLSHMEM_DEVICE void aclshmemx_roce_quiet(uint32_t pe, __ubuf__ T* buf, uint32_t sync_id)
{
    __gm__ ACLSHMEMAIVRDMAInfo* RDMAInfo = aclshmemi_qp_info_fetch();
    uint32_t qpNum = RDMAInfo->qpNum;

    AscendC::LocalTensor<uint32_t> ub_tensor_32;
    ub_tensor_32.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_32.address_.bufferAddr = reinterpret_cast<uint64_t>(buf);
    ub_tensor_32.address_.dataLen = UB_ALIGN_SIZE;
    AscendC::LocalTensor<uint64_t> ub_tensor_64;
    ub_tensor_64.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
    ub_tensor_64.address_.bufferAddr = reinterpret_cast<uint64_t>(buf) + UB_ALIGN_SIZE;
    ub_tensor_64.address_.dataLen = UB_ALIGN_SIZE;

    for (uint32_t qpIdx = 0; qpIdx < qpNum; qpIdx++) {
        __gm__ ACLSHMEMWQCtx* qpCtxEntry =
            (__gm__ ACLSHMEMWQCtx*)(RDMAInfo->sqPtr + (pe * qpNum + qpIdx) * sizeof(ACLSHMEMWQCtx));
        auto curHardwareHeadAddr = qpCtxEntry->headAddr;
        dcci_cachelines((__gm__ uint8_t*)curHardwareHeadAddr, 8);
        uint32_t curHead = *(__gm__ uint32_t*)(curHardwareHeadAddr);
        aclshmemi_roce_poll_cq(pe, qpIdx, curHead, ub_tensor_64, ub_tensor_32, sync_id);
    }
}

#endif