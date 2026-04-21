/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLSHMEM_RDMA_DEVICE_BACKEND_HNS_1825_HPP
#define ACLSHMEM_RDMA_DEVICE_BACKEND_HNS_1825_HPP

#include "rdma_device_backend_base.h"

typedef struct {
    // Control Segment
    union {
        struct {
            uint32_t o : 1;     // Owner
            uint32_t ctrlSl : 2;
            uint32_t csl : 2;
            uint32_t difSl : 3;
            uint32_t cr : 1;
            uint32_t df : 1;
            uint32_t va : 1;
            uint32_t tsl : 5;
            uint32_t cf : 1;
            uint32_t wf : 1;
            uint32_t rsvd0 : 4;
            uint32_t rrvSl : 2;
            uint32_t bdsLen : 8;
        } bs;
        uint32_t value;
    } dw0;
    union {
        struct {
            uint32_t cl : 4;
            uint32_t rsvd1 : 8;
            uint32_t maskPi : 20;
        } bs;
        uint32_t value;
    } dw1;
} RoceWqeCtrlSeg;

typedef struct {
    // Task Segment
    union {
        struct {
            uint32_t se : 1;
            uint32_t f : 1;
            uint32_t c : 1;
            uint32_t opType : 5;
            uint32_t so : 1;
            uint32_t rsvd0 : 3;
            uint32_t dif : 1;
            uint32_t ext : 1;
            uint32_t xrcSrqn : 18;
        } bs;
        uint32_t value;
    } dw0;
} RoceWqeTaskSeg;
 	 
typedef struct {
    uint32_t bufAddrHigh32;
    uint32_t bufAddrLow32;
    uint32_t rLen;
    uint32_t leKey;
} RoceWqeDataSeg;
 	 
typedef struct {
    RoceWqeCtrlSeg ctrl;
    uint64_t doorbell;
    RoceWqeTaskSeg task;
    uint32_t dataLen;
    uint32_t immeData;
    uint32_t firstLast  : 1;
    uint32_t nxtEthHdr  : 7;
    uint32_t cmdLen     : 8;
    uint32_t rsvd0      : 8;
    uint32_t lastExtLen : 8;
    uint32_t vaHigh32;
    uint32_t vaLow32;
    uint32_t rKey;
    uint32_t rsvd1;
    RoceWqeDataSeg data;
} RoceWqeEntry;
 	 
typedef struct {
    uint32_t cqe0;
    uint32_t cqe1;
    uint32_t cqe2;
    uint32_t cqe3;
    uint32_t cqe4;
    uint32_t cqe5;
    uint32_t cqe6;
    uint32_t cqe7;
} RoceCqeEntry;

typedef struct {
    union {
        struct {
            uint32_t pi         : 8;
            uint32_t resv       : 8;
            uint32_t xrcvld     : 1;
            uint32_t vxlan      : 1;
            uint32_t mtuShift   : 3;
            uint32_t sgidIndex  : 7;
            uint32_t queueId    : 4;
            uint32_t qpn        : 20;
            uint32_t cntxSize   : 2;
            uint32_t n          : 1;
            uint32_t c          : 1;
            uint32_t cos        : 3;
            uint32_t type       : 5;
        } bs;
        uint64_t value;
    } dw0;
} RoceDbEntry;

#define HCOMM_WQE_BDSL_OFFSET 0
#define HCOMM_WQE_TSL_OFFSET 16
#define HCOMM_WQE_VA_OFFSET 21
#define HCOMM_WQE_CR_OFFSET 23
#define HCOMM_WQE_CTRLSL_OFFSET 29
#define HCOMM_WQE_CL_OFFSET 28
#define HCOMM_WQE_OWNER_OFFSET 31
#define HCOMM_WQE_OP_TYPE_OFFSET 24
#define HCOMM_WQE_C_OFFSET 29

constexpr uint32_t ROCE_SQ_DOORBELL_TYPE = 2;
constexpr uint32_t ROCE_INIT_SQ_DB_SGIT_IDX = 1;

enum class aclshmemi_rdma_1825_opcode_t : uint32_t {
    OP_RDMA_WRITE           = 4,
    OP_RDMA_WRITE_WITH_IMM  = 5,
    OP_RDMA_READ            = 8
};


__aicore__ inline uint32_t HtoNL(uint32_t x)
{
    return ((((x) & 0xff000000) >> 24) | (((x) & 0x00ff0000) >> 8) | (((x) & 0x0000ff00) << 8)
            | (((x) & 0x000000ff) << 24));
}

ACLSHMEM_DEVICE uint32_t aclshmemi_roce_fill_wqe_write_read(
    aclshmemi_rdma_send_wr &wr,
    __gm__ aclshmemi_rdma_sq_ctx*& sq_context,
    __gm__ uint8_t* wqe_addr, uint32_t cur_head, aclshmemi_rdma_1825_opcode_t opcode)
{
    // Write WQE to HBM
    uint8_t owner = ((cur_head & sq_context->depth) != 0);
    uint32_t byte4 = HtoNL(owner << HCOMM_WQE_OWNER_OFFSET | 2U << HCOMM_WQE_CTRLSL_OFFSET | 1U << HCOMM_WQE_CR_OFFSET
 	               | 1U << HCOMM_WQE_VA_OFFSET | 4U << HCOMM_WQE_TSL_OFFSET | 2U << HCOMM_WQE_BDSL_OFFSET);

    // RoceWqeEntry
    *(__gm__ uint32_t*)(wqe_addr)        = byte4;                                        // ctrl.dw0.value
    *(__gm__ uint32_t*)(wqe_addr + 4)    = HtoNL(1U << HCOMM_WQE_CL_OFFSET);             // ctrl.dw1.value
    *(__gm__ uint32_t*)(wqe_addr + 8)    = 0;                                            // doorbell
    *(__gm__ uint32_t*)(wqe_addr + 16)   = HtoNL((uint32_t)opcode << HCOMM_WQE_OP_TYPE_OFFSET | 1U << HCOMM_WQE_C_OFFSET); // task.dw0.value
    *(__gm__ uint32_t*)(wqe_addr + 20)   = HtoNL(wr.message_len);
    *(__gm__ uint32_t*)(wqe_addr + 24)   = 0;                                            // immeData, firstLast, nxtEthHdr, cmdLen, rsvd0, lastExtLen
    *(__gm__ uint32_t*)(wqe_addr + 28)   = HtoNL(((uint64_t)wr.remote_addr + wr.message_len) >> 32);
    *(__gm__ uint32_t*)(wqe_addr + 32)   = HtoNL(((uint64_t)wr.remote_addr + wr.message_len) & 0xffffffff);
    *(__gm__ uint32_t*)(wqe_addr + 36)   = HtoNL(wr.rkey);
    *(__gm__ uint32_t*)(wqe_addr + 40)   = 0;    // rsvd1
    *(__gm__ uint32_t*)(wqe_addr + 44)   = HtoNL((uint64_t)wr.local_addr >> 32);          // data.bufAddrHigh32
    *(__gm__ uint32_t*)(wqe_addr + 48)   = HtoNL((uint64_t)wr.local_addr & 0xffffffff);   // data.bufAddrLow32
    *(__gm__ uint32_t*)(wqe_addr + 52)   = (uint32_t)wr.message_len;
    *(__gm__ uint32_t*)(wqe_addr + 52)   = HtoNL(1 << 31 | wr.lkey);

    ACLSHMEM_DEBUG_FUNC(aclshmemi_kernel_printf, "[Core %d] Fill Wqe Success !!\n", (uint32_t)AscendC::GetBlockIdx());

    return sizeof(RoceWqeEntry);
}

// Note: Here Map public aclshmemi_rdma_opcode_t to vendor-specific Opcode here
template<>
ACLSHMEM_DEVICE uint32_t aclshmemi_roce_fill_wqe<aclshmemi_rdma_backend_t::HNS_1825, aclshmemi_rdma_opcode_t::OP_RDMA_WRITE>(
    aclshmemi_rdma_send_wr &wr,
    __gm__ aclshmemi_rdma_sq_ctx*& sq_context,
    __gm__ uint8_t* wqe_addr, uint32_t cur_head)
{
    return aclshmemi_roce_fill_wqe_write_read(
        wr, sq_context, wqe_addr, cur_head, aclshmemi_rdma_1825_opcode_t::OP_RDMA_WRITE);
}

// Note: Here Map public aclshmemi_rdma_opcode_t to vendor-specific Opcode here
template<>
ACLSHMEM_DEVICE uint32_t aclshmemi_roce_fill_wqe<aclshmemi_rdma_backend_t::HNS_1825, aclshmemi_rdma_opcode_t::OP_RDMA_READ>(
    aclshmemi_rdma_send_wr &wr,
    __gm__ aclshmemi_rdma_sq_ctx*& sq_context,
    __gm__ uint8_t* wqe_addr, uint32_t cur_head)
{
    return aclshmemi_roce_fill_wqe_write_read(
        wr, sq_context, wqe_addr, cur_head, aclshmemi_rdma_1825_opcode_t::OP_RDMA_READ);
}

template<>
ACLSHMEM_DEVICE void aclshmemi_roce_ring_sq_doorbell<aclshmemi_rdma_backend_t::HNS_1825>(
    __gm__ aclshmemi_rdma_sq_ctx*& sq_context, uint32_t cur_head,
    AscendC::LocalTensor<uint64_t>& ub_local64, AscendC::LocalTensor<uint32_t>& ub_local32, uint32_t sync_id)
{
    // RoceDbEntry
    RoceDbEntry db = {0};
    db.dw0.bs.type = ROCE_SQ_DOORBELL_TYPE;
    db.dw0.bs.c = 0;
    db.dw0.bs.n = 0;
    db.dw0.bs.cntxSize = 1;
    db.dw0.bs.qpn = sq_context->wqn;
    db.dw0.bs.mtuShift = 0;
    db.dw0.bs.resv = 0;
    db.dw0.bs.pi = 0;
    db.dw0.bs.sgidIndex = ROCE_INIT_SQ_DB_SGIT_IDX;
    db.dw0.bs.cos = 0x7;

    // Build DB
    uint64_t db_value = 0;
    db_value |= (db.dw0.value & 0xffffffff);
    db_value |= ((uint64_t)((db.dw0.value >> 32) | ((cur_head >> 8) & 0xff))) << 32;

    // Ring DB
    st_dev(db_value, (__gm__ uint64_t*)sq_context->db_addr, 0);

    // Update Sq PI
    st_dev(cur_head, (__gm__ uint64_t*)sq_context->head_addr, 0);
}

// Shard Helper: Post-Send orchestration for RDMA WRITE/READ
template<aclshmemi_rdma_opcode_t OP_CODE>
ACLSHMEM_DEVICE void aclshmemi_roce_post_send_read_write(
    aclshmemi_rdma_send_wr &wr,
    uint32_t pe, uint32_t qp_idx,
    AscendC::LocalTensor<uint64_t>& ub_local64, AscendC::LocalTensor<uint32_t>& ub_local32, uint32_t sync_id)
{
    __gm__ aclshmemi_rdma_info* rdma_info = aclshmemi_qp_info_fetch();
    uint32_t qp_num = rdma_info->qp_num;
    
    __gm__ aclshmemi_rdma_sq_ctx* sq_context =
        (__gm__ aclshmemi_rdma_sq_ctx*)(rdma_info->sq_ptr + (pe * qp_num + qp_idx) * sizeof(aclshmemi_rdma_sq_ctx));
    auto mem_info_table = rdma_info->mem_ptr;
    auto sq_base_addr = sq_context->buf_addr;
    auto wqe_size = sq_context->wqe_size;
    auto depth = sq_context->depth;

    auto sq_pi_addr = sq_context->head_addr;
    auto sq_ci_addr = sq_context->tail_addr;
    uint32_t cur_head = ld_dev((__gm__ uint32_t*)sq_pi_addr, 0);
    uint32_t cur_tail = ld_dev((__gm__ uint32_t*)sq_ci_addr, 0);

    // Poll CQ if send queue is full
    if ((cur_head + 10) % depth == (cur_tail) % depth) {
        aclshmemi_roce_poll_cq<aclshmemi_rdma_backend_t::HNS_1825>(pe, qp_idx, cur_tail + ACLSHMEM_NUM_CQE_PER_POLL_CQ, ub_local64, ub_local32, sync_id);
    }

    __gm__ uint8_t* wqe_addr = (__gm__ uint8_t*)(sq_base_addr + wqe_size * (cur_head % depth));

    __gm__ aclshmemi_rdma_mem_info* remote_mem_info = (__gm__ aclshmemi_rdma_mem_info*)(mem_info_table + sizeof(aclshmemi_rdma_mem_info) * pe);
    __gm__ aclshmemi_rdma_mem_info* local_mem_info = (__gm__ aclshmemi_rdma_mem_info*)(mem_info_table + sizeof(aclshmemi_rdma_mem_info) * aclshmemi_get_my_pe());
    wr.rkey = remote_mem_info->rkey;
    wr.lkey = local_mem_info->lkey;

    // Write WQE to HBM
    uint32_t wqe_total_size = 0;
    wqe_total_size = aclshmemi_roce_fill_wqe<aclshmemi_rdma_backend_t::HNS_1825, OP_CODE>(wr, sq_context, wqe_addr, cur_head);

    // WQE & SGE cache flush
    dcci_cachelines(wqe_addr, wqe_total_size);
    cur_head++;

    aclshmemi_roce_ring_sq_doorbell<aclshmemi_rdma_backend_t::HNS_1825>(sq_context, cur_head, ub_local64, ub_local32, sync_id);
}

template<>
ACLSHMEM_DEVICE void aclshmemi_roce_post_send<aclshmemi_rdma_backend_t::HNS_1825, aclshmemi_rdma_opcode_t::OP_RDMA_WRITE>(
    aclshmemi_rdma_send_wr &wr,
    uint32_t pe, uint32_t qp_idx,
    AscendC::LocalTensor<uint64_t>& ub_local64, AscendC::LocalTensor<uint32_t>& ub_local32, uint32_t sync_id)
{
    aclshmemi_roce_post_send_read_write<aclshmemi_rdma_opcode_t::OP_RDMA_WRITE>(
        wr, pe, qp_idx, ub_local64, ub_local32, sync_id);
}

template<>
ACLSHMEM_DEVICE void aclshmemi_roce_post_send<aclshmemi_rdma_backend_t::HNS_1825, aclshmemi_rdma_opcode_t::OP_RDMA_READ>(
    aclshmemi_rdma_send_wr &wr,
    uint32_t pe, uint32_t qp_idx,
    AscendC::LocalTensor<uint64_t>& ub_local64, AscendC::LocalTensor<uint32_t>& ub_local32, uint32_t sync_id)
{
    aclshmemi_roce_post_send_read_write<aclshmemi_rdma_opcode_t::OP_RDMA_READ>(
        wr, pe, qp_idx, ub_local64, ub_local32, sync_id);
}

template<>
ACLSHMEM_DEVICE void aclshmemi_roce_ring_cq_doorbell<aclshmemi_rdma_backend_t::HNS_1825>(
    uint32_t pe, uint32_t qp_idx, uint32_t cur_tail,
    AscendC::LocalTensor<uint64_t>& ub_local64, AscendC::LocalTensor<uint32_t>& ub_local32, uint32_t sync_id)
{
    __gm__ aclshmemi_rdma_info* rdma_info = aclshmemi_qp_info_fetch();
    uint32_t qp_num = rdma_info->qp_num;

    // Update Cq CI
    __gm__ aclshmemi_rdma_cq_ctx* cq_context =
        (__gm__ aclshmemi_rdma_cq_ctx*)(rdma_info->scq_ptr + (pe * qp_num + qp_idx) * sizeof(aclshmemi_rdma_cq_ctx));
    st_dev(cur_tail, (__gm__ uint64_t*)cq_context->tail_addr, 0);

    // Update SQ CI
    __gm__ aclshmemi_rdma_sq_ctx* wqCtxEntry =
        (__gm__ aclshmemi_rdma_sq_ctx*)(rdma_info->sq_ptr + (pe * qp_num + qp_idx) * sizeof(aclshmemi_rdma_sq_ctx));
    st_dev(cur_tail, (__gm__ uint32_t*)wqCtxEntry->tail_addr, 0);

    ACLSHMEM_DEBUG_FUNC(aclshmemi_kernel_printf, "[Core %d] Update sq CI: %d, cq CI: %d \n", 
            (uint32_t)AscendC::GetBlockIdx(), cur_tail, cur_tail);
}

template<>
ACLSHMEM_DEVICE uint32_t aclshmemi_roce_poll_cq<aclshmemi_rdma_backend_t::HNS_1825>(
    uint32_t pe, uint32_t qp_idx, uint32_t target_idx,
    AscendC::LocalTensor<uint64_t>& ub_local64,
    AscendC::LocalTensor<uint32_t>& ub_local32, uint32_t sync_id)
{
    if (target_idx == 0) {
        return 0;
    }
    __gm__ aclshmemi_rdma_info* rdma_info = aclshmemi_qp_info_fetch();

    uint32_t qp_num = rdma_info->qp_num;
    __gm__ aclshmemi_rdma_cq_ctx* cq_context =
        (__gm__ aclshmemi_rdma_cq_ctx*)(rdma_info->scq_ptr + (pe * qp_num + qp_idx) * sizeof(aclshmemi_rdma_cq_ctx));
    auto cq_base_addr = cq_context->buf_addr;
    auto cqe_size = cq_context->cqe_size;
    auto cqn = cq_context->cqn;
    auto depth = cq_context->depth;
    auto cq_ci_addr = cq_context->tail_addr;

    // Need HtoNL (Big-Endian)
    uint32_t cur_tail = ld_dev((__gm__ uint32_t*)cq_ci_addr, 0);

    cur_tail = HtoNL(cur_tail);
    while (cur_tail != target_idx) {
        uint8_t owner = (cur_tail & (depth + 1)) == 0 ? 0 : 1;
        __gm__ RoceCqeEntry* cqe_addr = (__gm__ RoceCqeEntry*)(cq_base_addr + (cur_tail & depth) * cqe_size);
    
        //  cqeUB->cqe0
        uint32_t cqe_cqe0 = ld_dev((__gm__ uint32_t*)cqe_addr, 0);
        while ((((cqe_cqe0 >> 31) & 0x1) == owner) && ((cqe_cqe0 & 0xfffff) == cqn)) {
            int64_t tmp = AscendC::GetSystemCycle(); // reserved for timeout check
            cqe_cqe0 = ld_dev((__gm__ uint32_t*)cqe_addr, 0);
        }

        ACLSHMEM_DEBUG_FUNC(aclshmemi_kernel_printf, "[Core %d] Parse %d cqe success !!\n", 
                (uint32_t)AscendC::GetBlockIdx(), cur_tail);

        cur_tail++;
    }
    cur_tail = HtoNL(cur_tail);

    aclshmemi_roce_ring_cq_doorbell<aclshmemi_rdma_backend_t::HNS_1825>(pe, qp_idx, cur_tail, ub_local64, ub_local32, sync_id);
    return 0;
}

#endif  // ACLSHMEM_RDMA_DEVICE_BACKEND_HNS_1825_HPP