/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLSHMEMI_MULTI_INSTANCE_H
#define ACLSHMEMI_MULTI_INSTANCE_H

#include <iostream>
#include <algorithm>
#include "stdint.h"

#include "mem/shmemi_mm.h"
#include "team/shmemi_team.h"

#include "shmemi_host_def.h"
#include "host_device/shmem_common_types.h"

#include "utils/shmemi_logger.h"
#include "init/init_backends/default/shmemi_init_default.h"

class aclshmem_instance {
public:
    aclshmem_instance() {
        state = ACLSHMEM_DEVICE_HOST_STATE_INITIALIZER;
        boot_handle = ACLSHMEM_BOOTSTARP_HANDLE_INITIALIZER;
    }

    aclshmem_instance(int inst_id) : aclshmem_instance() {
        instance_id = inst_id;
    }

    aclshmem_instance(aclshmem_instance_ctx *aclshmem_ctx) : aclshmem_instance() {
        instance_id = aclshmem_ctx->id;
        device_meta_offset = aclshmem_ctx->offset;
    }

    aclshmem_instance(int inst_id, int pe_id, int pe_size) : aclshmem_instance(inst_id) {
        rank_id = pe_id;
        rank_size = pe_size;
    }

    ~aclshmem_instance() {};

    const int get_instance_id() {
        return instance_id;
    }

    const uint32_t get_rank_id() {
        return rank_id;
    }

    const uint32_t get_rank_size() {
        return rank_size;
    }

    const uint32_t get_device_id() {
        return device_id;
    }

    // init interface
    int instance_init();

    int set_attr(aclshmemx_init_attr_t *attributes);

    int memory_manager_init();

    int team_init();

    int sync_init();

    int sync_finalize();

    int team_finalize();

    int memory_manager_finalize();

    int instance_finalize();

    // host_device interface
    int update_device_state();

    // bootstrap interface
    int barrier_all();

    // initialized params
    bool attr_init;

    // bootstrap 
    aclshmemi_bootstrap_handle_t boot_handle;

    // shmem control plane
    aclshmemx_init_attr_t attribute;
    aclshmem_device_host_state_t state;
    aclshmemi_host_trans_state_t transport_state;

    // init_manager
    aclshmemi_init_default *init_manager = NULL;

    // memory_manager
    memory_heap *memory_manager = NULL;

private:
    // instance unique id
    uint64_t instance_id;
    uint64_t device_meta_offset;

    // basic params
    uint32_t rank_id;
    uint32_t rank_size;
    uint32_t device_id;
};

#endif  // ACLSHMEMI_MULTI_INSTANCE_H