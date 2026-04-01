/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLSHMEM_DEVICE_RDMA_BACKEND_ASCEND_C220_HPP
#define ACLSHMEM_DEVICE_RDMA_BACKEND_ASCEND_C220_HPP

#include "shmemi_device_rdma.h"
#include "shmem_device_rdma_backend.h"

template<>
ACLSHMEM_DEVICE void aclshmemi_roce_poll_cq_update_info<ACLSHMEMAIVRDMABackend::ASCEND_C220>(
    AscendC::LocalTensor<uint64_t>& ubLocal64, AscendC::LocalTensor<uint32_t>& ubLocal32, uint32_t& curTail,
    uint32_t& pe, uint32_t& qpIdx, uint32_t sync_id)
{
    __gm__ ACLSHMEMAIVRDMAInfo* RDMAInfo = aclshmemi_qp_info_fetch();

    uint32_t qpNum = RDMAInfo->qpNum;
    __gm__ ACLSHMEMCQCtx* cqCtxEntry =
        (__gm__ ACLSHMEMCQCtx*)(RDMAInfo->scqPtr + (pe * qpNum + qpIdx) * sizeof(ACLSHMEMCQCtx));
    AscendC::DataCopyExtParams copyParamsTail{1, 1 * sizeof(uint32_t), 0, 0, 0};

    // Ring CQ Doorbell
    auto cqDBAddr = cqCtxEntry->dbAddr;
    if (cqCtxEntry->dbMode == ACLSHMEMDBMode::SW_DB) {
        ubLocal32.SetValue(0, (uint32_t)(curTail & 0xFFFFFF));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(sync_id);
        AscendC::GlobalTensor<uint32_t> CQDBGlobalTensor;
        CQDBGlobalTensor.SetGlobalBuffer((__gm__ uint32_t*)cqDBAddr);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(sync_id);
        AscendC::DataCopyPad(CQDBGlobalTensor, ubLocal32, copyParamsTail);
    } else if (cqCtxEntry->dbMode == ACLSHMEMDBMode::HW_DB) {
        uint64_t doorBellInfo = 0;
        doorBellInfo |= cqCtxEntry->cqn; // [0:23] DB_TAG = qp_num
        doorBellInfo |= 3 << 24; // [24:27] DB_CMD = HNS_ROCE_V2_CQ_DB_PTR(3)
        doorBellInfo |= (uint64_t)(curTail & 0xFFFFFF) << 32; // [32:55] DB_CQ_CI = cq.tail
        doorBellInfo |= (uint64_t)1 << 56; // [56:56] DB_CQ_CMD_SN = 1
        ubLocal64.SetValue(0, doorBellInfo);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(sync_id);
        AscendC::GlobalTensor<uint64_t> DBGlobalTensor;
        DBGlobalTensor.SetGlobalBuffer((__gm__ uint64_t*)cqDBAddr);
        AscendC::DataCopyExtParams copyParams{1, 1 * sizeof(uint64_t), 0, 0, 0};
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(sync_id);
        AscendC::DataCopyPad(DBGlobalTensor, ubLocal64, copyParams);
    }

    // Update WQ tail
    __gm__ ACLSHMEMWQCtx* wqCtxEntry =
        (__gm__ ACLSHMEMWQCtx*)(RDMAInfo->sqPtr + (pe * qpNum + qpIdx) * sizeof(ACLSHMEMWQCtx));
    auto curWQTailAddr = wqCtxEntry->tailAddr;
    uint32_t curWQTail = *(__gm__ uint32_t*)(curWQTailAddr);
    ubLocal32.SetValue(0, curTail);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(sync_id);
    AscendC::GlobalTensor<uint32_t> WQTailGlobalTensor;
    WQTailGlobalTensor.SetGlobalBuffer((__gm__ uint32_t*)curWQTailAddr);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(sync_id);
    AscendC::DataCopyPad(WQTailGlobalTensor, ubLocal32, copyParamsTail);
    AscendC::PipeBarrier<PIPE_MTE3>();
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(sync_id);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(sync_id);
}

template<>
ACLSHMEM_DEVICE uint32_t aclshmemi_roce_poll_cq<ACLSHMEMAIVRDMABackend::ASCEND_C220>(
    uint32_t pe, uint32_t qpIdx, uint32_t idx, AscendC::LocalTensor<uint64_t> ubLocal64,
    AscendC::LocalTensor<uint32_t> ubLocal32, uint32_t sync_id)
{
    if (idx == 0) {
        return 0;
    }
    __gm__ ACLSHMEMAIVRDMAInfo* RDMAInfo = aclshmemi_qp_info_fetch();

    uint32_t qpNum = RDMAInfo->qpNum;
    __gm__ ACLSHMEMCQCtx* cqCtxEntry =
        (__gm__ ACLSHMEMCQCtx*)(RDMAInfo->scqPtr + (pe * qpNum + qpIdx) * sizeof(ACLSHMEMCQCtx));
    auto cqBaseAddr = cqCtxEntry->bufAddr;
    auto cqeSize = cqCtxEntry->cqeSize;
    auto depth = cqCtxEntry->depth;
    auto curHardwareTailAddr = cqCtxEntry->tailAddr;
    dcci_cachelines((__gm__ uint8_t*)curHardwareTailAddr, 8);
    uint32_t curTail = *(__gm__ uint32_t*)(curHardwareTailAddr);

    const uint32_t shiftWidth = 7;
    AscendC::DataCopyExtParams copyParamsTail{1, 1 * sizeof(uint32_t), 0, 0, 0};
    while (curTail != idx) {
        __gm__ ACLSHMEMcqeCtx* cqeAddr = (__gm__ ACLSHMEMcqeCtx*)(cqBaseAddr + cqeSize * (curTail & (depth - 1)));
        uint32_t cqeByte4 = *(__gm__ uint32_t*)cqeAddr;
        while (((cqeByte4 & (1 << shiftWidth)) != 0) == ((curTail & depth) != 0)) {
            int64_t tmp = AscendC::GetSystemCycle(); // reserved for timeout check
            dcci_cachelines((__gm__ uint8_t*)cqeAddr, 32);
            cqeByte4 = *(__gm__ uint32_t*)cqeAddr;
        }
        curTail++;
        uint32_t wqn = cqeAddr->byte16 & 0xFFFFFF; // reserved for multi WQ share the same CQ

        // Check CQE status
        uint32_t status = (cqeAddr->byte4 >> 8) & 0xFF;
        if (status) {
            return status;
        }
    }

    // Update CQ tail
    ubLocal32.SetValue(0, (uint32_t)curTail);
    AscendC::GlobalTensor<uint32_t> TailGlobalTensor;
    TailGlobalTensor.SetGlobalBuffer((__gm__ uint32_t*)curHardwareTailAddr);
    AscendC::DataCopyPad(TailGlobalTensor, ubLocal32, copyParamsTail);

    aclshmemi_roce_poll_cq_update_info<ACLSHMEMAIVRDMABackend::ASCEND_C220>(ubLocal64, ubLocal32, curTail, pe, qpIdx,
                                                                            sync_id);
    return 0;
}

// Returns the final size of WQE
ACLSHMEM_DEVICE uint32_t aclshmemi_rdma_c220_fill_wqe_write_read(__gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr,
                                                                 uint32_t pe, uint64_t messageLen,
                                                                 __gm__ uint8_t* wqeAddr, uint32_t curHead,
                                                                 ACLSHMEMAIVOPCODE opcode,
                                                                 uint64_t ACLSHMEMmemInfoTable)
{
    constexpr uint32_t shift = 13;
    // Write WQE to HBM
    uint64_t ownBit = (curHead >> shift) & 0x1;
    uint32_t byte4 = (uint32_t)opcode & 0x1F; // [0:4] opcode
    byte4 |= ((~ownBit) << 7) & (1 << 7); // [7] owner_bit
    byte4 |= 1 << 8; // [8] IBV_SEND_SINGNALED
    *(__gm__ uint32_t*)(wqeAddr) = byte4; // control set by local parameter, see above lines
    *(__gm__ uint32_t*)(wqeAddr + 4) = messageLen; // message size in bytes
    *(__gm__ uint32_t*)(wqeAddr + 8) = 0; // immtdata is always 0 till we provide poll CQ flow in AIV
    *(__gm__ uint32_t*)(wqeAddr + 12) = 1 << 24; // [120:127] num_sge = 1
    *(__gm__ uint32_t*)(wqeAddr + 16) = 0; // [128:151] start_sge_index = 0
    __gm__ ACLSHMEMmemInfo* remoteMemInfo =
        (__gm__ ACLSHMEMmemInfo*)(ACLSHMEMmemInfoTable + sizeof(ACLSHMEMmemInfo) * pe);
    *(__gm__ uint32_t*)(wqeAddr + 20) = remoteMemInfo->rkey; // rkey
    *(__gm__ uint64_t*)(wqeAddr + 24) = (uint64_t)remoteAddr; // remote VA

    // Write SGE to HBM
    __gm__ uint8_t* sgeAddr = wqeAddr + sizeof(ACLSHMEMwqeCtx);
    *(__gm__ uint32_t*)(sgeAddr) = messageLen; // message size in bytes
    __gm__ ACLSHMEMmemInfo* localMemInfo =
        (__gm__ ACLSHMEMmemInfo*)(ACLSHMEMmemInfoTable + sizeof(ACLSHMEMmemInfo) * aclshmemi_get_my_pe());
    *(__gm__ uint32_t*)(sgeAddr + 4) = localMemInfo->lkey; // lkey
    *(__gm__ uint64_t*)(sgeAddr + 8) = (uint64_t)localAddr; // local VA
    return sizeof(ACLSHMEMwqeCtx) + sizeof(ACLSHMEMsegCtx);
}

template<>
ACLSHMEM_DEVICE uint32_t aclshmemi_rdma_fill_wqe<ACLSHMEMAIVRDMABackend::ASCEND_C220>(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint32_t pe, uint32_t qpIdx, ACLSHMEMAIVOPCODE opcode,
    uint64_t messageLen, AscendC::LocalTensor<uint64_t>& ubLocal64, AscendC::LocalTensor<uint32_t>& ubLocal32,
    uint32_t sync_id, __gm__ uint8_t* wqeAddr, uint32_t curHead, uint64_t ACLSHMEMmemInfoTable)
{
    switch (opcode) {
        case ACLSHMEMAIVOPCODE::OP_RDMA_WRITE:
        case ACLSHMEMAIVOPCODE::OP_RDMA_READ: {
            return aclshmemi_rdma_c220_fill_wqe_write_read(remoteAddr, localAddr, pe, messageLen, wqeAddr, curHead,
                                                           opcode, ACLSHMEMmemInfoTable);
        }
        default: {
#ifdef ENABLE_ASCENDC_DUMP
            AscendC::PRINTF("RDMA Backend ASCEND_C220 does not support opcode %u\n", (uint8_t)opcode);
#endif // ENABLE_ASCENDC_DUMP
            return 0;
        }
    }
}

template<>
ACLSHMEM_DEVICE uint32_t aclshmemi_rdma_fill_wqe<ACLSHMEMAIVRDMABackend::ASCEND_C220, ACLSHMEMAIVOPCODE::OP_RDMA_WRITE>(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint32_t pe, uint32_t qpIdx, ACLSHMEMAIVOPCODE opcode,
    uint64_t messageLen, AscendC::LocalTensor<uint64_t>& ubLocal64, AscendC::LocalTensor<uint32_t>& ubLocal32,
    uint32_t sync_id, __gm__ uint8_t* wqeAddr, uint32_t curHead, uint64_t ACLSHMEMmemInfoTable)
{
    return aclshmemi_rdma_c220_fill_wqe_write_read(remoteAddr, localAddr, pe, messageLen, wqeAddr, curHead, opcode,
                                                   ACLSHMEMmemInfoTable);
}

template<>
ACLSHMEM_DEVICE uint32_t aclshmemi_rdma_fill_wqe<ACLSHMEMAIVRDMABackend::ASCEND_C220, ACLSHMEMAIVOPCODE::OP_RDMA_READ>(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint32_t pe, uint32_t qpIdx, ACLSHMEMAIVOPCODE opcode,
    uint64_t messageLen, AscendC::LocalTensor<uint64_t>& ubLocal64, AscendC::LocalTensor<uint32_t>& ubLocal32,
    uint32_t sync_id, __gm__ uint8_t* wqeAddr, uint32_t curHead, uint64_t ACLSHMEMmemInfoTable)
{
    return aclshmemi_rdma_c220_fill_wqe_write_read(remoteAddr, localAddr, pe, messageLen, wqeAddr, curHead, opcode,
                                                   ACLSHMEMmemInfoTable);
}

template<>
ACLSHMEM_DEVICE void aclshmemi_rdma_post_send_update_info<ACLSHMEMAIVRDMABackend::ASCEND_C220>(
    AscendC::LocalTensor<uint64_t>& ubLocal64, AscendC::LocalTensor<uint32_t>& ubLocal32, uint32_t& curHead,
    __gm__ ACLSHMEMWQCtx*& qpCtxEntry, uint32_t sync_id)
{
    uint64_t doorBellInfo = 0;
    doorBellInfo |= qpCtxEntry->wqn; // [0:23] DB_TAG = qp_num
    doorBellInfo |= 0 << 24; // [24:27] DB_CMD = HNS_ROCE_V2_SQ_DB(0)
    doorBellInfo |= ((uint64_t)curHead % 65536) << 32; // [32:47] DB_PI = sq.head
    doorBellInfo |= (uint64_t)(qpCtxEntry->sl) << 48; // [48:50] DB_SL = qp.sl

    auto curHardwareHeadAddr = qpCtxEntry->headAddr;

    __gm__ uint64_t* doorBellAddr = (__gm__ uint64_t*)(qpCtxEntry->dbAddr);

    ubLocal64.SetValue(0, doorBellInfo);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(sync_id);
    AscendC::GlobalTensor<uint64_t> DBGlobalTensor;
    DBGlobalTensor.SetGlobalBuffer(doorBellAddr);
    AscendC::DataCopyExtParams copyParams{1, 1 * sizeof(uint64_t), 0, 0, 0};
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(sync_id);
    AscendC::DataCopyPad(DBGlobalTensor, ubLocal64, copyParams);

    ubLocal32.SetValue(0, (uint32_t)curHead);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(sync_id);
    AscendC::GlobalTensor<uint32_t> HeadGlobalTensor;
    HeadGlobalTensor.SetGlobalBuffer((__gm__ uint32_t*)curHardwareHeadAddr);
    AscendC::DataCopyExtParams copyParamsHead{1, 1 * sizeof(uint32_t), 0, 0, 0};
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(sync_id);
    AscendC::DataCopyPad(HeadGlobalTensor, ubLocal32, copyParamsHead);
    AscendC::PipeBarrier<PIPE_MTE3>();
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(sync_id);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(sync_id);
}

#endif // ACLSHMEM_DEVICE_RDMA_BACKEND_ASCEND_C220_HPP