/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <iostream>
#include <sstream>
#include <netdb.h>
#include <arpa/inet.h>
#include <functional>
#include <unordered_set>

#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "shmemi_host_common.h"
#include "host/shmem_host_def.h"

#ifdef BACKEND_HYBM
#include "store_factory.h"
#endif

using namespace std;

constexpr int DEFAULT_FLAG = 0;
constexpr int DEFAULT_ID = 0;
constexpr int DEFAULT_TEVENT = 0;
constexpr int DEFAULT_BLOCK_NUM = 1;

aclshmem_device_host_state_t g_state = ACLSHMEM_DEVICE_HOST_STATE_INITIALIZER;
aclshmem_host_state_t g_state_host = {nullptr, DEFAULT_TEVENT, DEFAULT_BLOCK_NUM};

aclshmemi_host_trans_state_t g_host_state;

// shmem multi-instance need
int g_instance_counter = 1;
std::map<int, aclshmem_instance*> g_instance_map = {};
std::vector<uint64_t> g_instance_heap_base(32, 0);

// shmem ctx multi-instance need
uint64_t g_instance_offset = 1;
std::map<uint64_t, aclshmem_instance_ctx*> aclshmem_ctx_domain = {};
std::vector<uint64_t> aclshmem_ctx_offset(32, 0);

// default for instance_id 0
aclshmem_instance_ctx default_ctx;

// g_instance_ctx for global use
aclshmem_instance_ctx g_instance_ctx;

// shmem global need
global_state_reigister *g_meta_state = nullptr;

int32_t version_compatible()
{
    int32_t status = ACLSHMEM_SUCCESS;
    return status;
}

int32_t aclshmemi_options_init()
{
    int32_t status = ACLSHMEM_SUCCESS;
    return status;
}

int32_t aclshmemi_state_init_attr(aclshmemx_init_attr_t *attributes)
{
    int32_t status = ACLSHMEM_SUCCESS;
    g_state.mype = attributes->my_pe;
    g_state.npes = attributes->n_pes;
    g_state.heap_size = attributes->local_mem_size + ACLSHMEM_EXTRA_SIZE;

    aclrtStream stream = nullptr;
    ACLSHMEM_CHECK_RET(aclrtCreateStream(&stream));
    g_state_host.default_stream = stream;
    g_state_host.default_event_id = DEFAULT_TEVENT;
    g_state_host.default_block_num = DEFAULT_BLOCK_NUM;
    return status;
}

int32_t aclshmem_instance_state_init_attr(shmem_init_attr_t *attributes, aclshmem_device_host_state_t *state)
{
    int32_t status = ACLSHMEM_SUCCESS;
    state->mype = attributes->my_pe;
    state->npes = attributes->n_pes;
    state->heap_size = attributes->local_mem_size + ACLSHMEM_EXTRA_SIZE;

    return status;
}

bool is_valid_data_op_engine_type(data_op_engine_type_t value)
{
    static const std::unordered_set<int> valid_values = {
        ACLSHMEM_DATA_OP_MTE,
        ACLSHMEM_DATA_OP_SDMA,
        ACLSHMEM_DATA_OP_ROCE
    };
    
    return valid_values.find(static_cast<int>(value)) != valid_values.end();
}

int32_t check_attr(aclshmemx_init_attr_t *attributes)
{
    SHM_LOG_DEBUG("check_attr my_pe=" << attributes->my_pe << " n_pes=" << attributes->n_pes << " local_mem_size=" << attributes->local_mem_size
                                      << " shm_init_timeout=" << attributes->option_attr.shm_init_timeout
                                      << " control_operation_timeout=" << attributes->option_attr.control_operation_timeout);
    SHM_VALIDATE_RETURN(attributes->my_pe >= 0, "my_pe is less than zero", ACLSHMEM_INVALID_VALUE);
    SHM_VALIDATE_RETURN(attributes->n_pes > 0, "n_pes is less than or equal to zero", ACLSHMEM_INVALID_VALUE);
    SHM_VALIDATE_RETURN(attributes->n_pes <= ACLSHMEM_MAX_PES, "n_pes is too large", ACLSHMEM_INVALID_VALUE);
    SHM_VALIDATE_RETURN(attributes->my_pe < attributes->n_pes, "my_pe is greater than or equal to n_pes", ACLSHMEM_INVALID_PARAM);
    SHM_VALIDATE_RETURN(attributes->local_mem_size > 0, "local_mem_size less than or equal to 0", ACLSHMEM_INVALID_VALUE);
    SHM_ASSERT_RETURN(attributes->local_mem_size <= ACLSHMEM_MAX_LOCAL_SIZE, ACLSHMEM_INVALID_VALUE);

    SHM_VALIDATE_RETURN(attributes->option_attr.shm_init_timeout != 0, "shm_init_timeout is zero", ACLSHMEM_INVALID_VALUE);
    SHM_VALIDATE_RETURN(attributes->option_attr.control_operation_timeout != 0, "control_operation_timeout is zero", ACLSHMEM_INVALID_VALUE);
    SHM_VALIDATE_RETURN(attributes->option_attr.data_op_engine_type > 0, "sockFd is invalid", ACLSHMEM_INVALID_VALUE);
    SHM_ASSERT_RETURN(is_valid_data_op_engine_type(attributes->option_attr.data_op_engine_type), ACLSHMEM_INVALID_VALUE);
    return ACLSHMEM_SUCCESS;
}

aclshmemi_init_base* init_manager = nullptr;

int32_t aclshmemi_control_barrier_all()
{
#ifdef BACKEND_HYBM
    return init_manager->aclshmemi_control_barrier_all();
#else
    return aclshmemi_control_barrier_all_default(g_boot_handle);
#endif
}

int32_t update_device_state()
{
    return init_manager->update_device_state((void *)&g_state, sizeof(aclshmem_device_host_state_t));
}


int32_t aclshmemx_init_status(void)
{
    if (!g_state.is_aclshmem_created)
        return ACLSHMEM_STATUS_NOT_INITIALIZED;
    else if (!g_state.is_aclshmem_initialized)
        return ACLSHMEM_STATUS_SHM_CREATED;
    else if (g_state.is_aclshmem_initialized)
        return ACLSHMEM_STATUS_IS_INITIALIZED;
    else
        return ACLSHMEM_STATUS_INVALID;
}

int aclshmemx_set_attr_uniqueid_args(int my_pe, int n_pes, int64_t local_mem_size,
                                    aclshmemx_uniqueid_t *uid,
                                    aclshmemx_init_attr_t *aclshmem_attr) {
    /* Save to uid_args */
    SHM_ASSERT_RETURN(local_mem_size <= ACLSHMEM_MAX_LOCAL_SIZE, ACLSHMEM_INVALID_VALUE);
    SHM_ASSERT_RETURN(n_pes <= ACLSHMEM_MAX_PES, ACLSHMEM_INVALID_VALUE);
    SHM_ASSERT_RETURN(my_pe < ACLSHMEM_MAX_PES, ACLSHMEM_INVALID_VALUE);
    aclshmemi_bootstrap_uid_state_t *uid_args = (aclshmemi_bootstrap_uid_state_t *)(uid);
    uid_args->my_pe = my_pe;
    uid_args->n_pes = n_pes;
    void * comm_args = reinterpret_cast<void *>(uid_args);
    aclshmem_attr->comm_args = comm_args;
    aclshmem_attr->my_pe = my_pe;
    aclshmem_attr->n_pes = n_pes;
    aclshmem_attr->local_mem_size = local_mem_size;
#ifdef BACKEND_HYBM
    std::string ipPort;
    if (uid_args->addr.type == ADDR_IPv6) {
        char ipStr[INET6_ADDRSTRLEN] = {0};
        if (inet_ntop(AF_INET6, &(uid_args->addr.addr.addr6.sin6_addr), ipStr, sizeof(ipStr)) == nullptr) {
            SHM_LOG_ERROR("inet_ntop failed for IPv6");
            return ACLSHMEM_INNER_ERROR;
        }
        uint16_t port = ntohs(uid_args->addr.addr.addr6.sin6_port);
        ipPort = "tcp6://[" + std::string(ipStr) + "]:" + std::to_string(port);
    } else {
        char ipStr[INET_ADDRSTRLEN] = {0};
        if (inet_ntop(AF_INET, &(uid_args->addr.addr.addr4.sin_addr), ipStr, sizeof(ipStr)) == nullptr) {
            SHM_LOG_ERROR("inet_ntop failed for IPv4");
            return ACLSHMEM_INNER_ERROR;
        }
        uint16_t port = ntohs(uid_args->addr.addr.addr4.sin_port);
        ipPort = "tcp://" + std::string(ipStr) + ":" + std::to_string(port);
    }
    std::copy(ipPort.begin(), ipPort.end(), aclshmem_attr->ip_port);
    aclshmem_attr->ip_port[ipPort.size()] = '\0';
    int attr_version = static_cast<int>((1 << 16) + sizeof(aclshmemx_init_attr_t));
    aclshmem_attr->option_attr = {attr_version, ACLSHMEM_DATA_OP_MTE, DEFAULT_TIMEOUT,
                               DEFAULT_TIMEOUT, DEFAULT_TIMEOUT, 0};
     aclshmem_attr->option_attr.sockFd = uid_args->inner_sockFd;
    SHM_LOG_INFO("extract ip port:" << ipPort);
#endif
    return ACLSHMEM_SUCCESS;
}

bool check_support_d2h()
{
#if defined(BACKEND_HYBM)
    SHM_LOG_WARN("Use BACKEND_HYBM, not support d2h feature");
    return false;
#else
    int32_t major_version = -1;
    int32_t minor_version = -1;
    int32_t patch_version = -1;
    if (aclrtGetVersion(&major_version, &minor_version, &patch_version) != 0) {
        SHM_LOG_WARN("aclrtGetVersion failed, disable d2h feature");
        return false;
    }
    if (major_version <= 1 && minor_version < 15) {
        SHM_LOG_WARN("The current AscendCL version is "
            << major_version << "." << minor_version << "." << patch_version << ", which does not support d2h.");
        return false;
    }
    return true;
#endif
}

int32_t aclshmemi_device_meta_init()
{
    int32_t status = ACLSHMEM_SUCCESS;
    int32_t device_id;
    ACLSHMEM_CHECK_RET(aclrtGetDevice(&device_id));
    if (g_meta_state == nullptr) {
        g_meta_state = new global_state_reigister(device_id, SVM_END_ADDR - GLOBAL_META_SIZE);

        // if new unsuccessfully
        if (g_meta_state->get_init_status() != 0) {
            return -1;
        }
    }
    return status;
}

int32_t aclshmemi_device_meta_finalize()
{
    if (g_meta_state != nullptr) {
        delete g_meta_state;
    }
    return ACLSHMEM_SUCCESS;
}

int aclshmem_instance_ctx_create(uint64_t instance_id)
{
    // Create aclshmem_instance_ctx
    aclshmem_instance_ctx *aclshmem_ctx = new aclshmem_instance_ctx{NULL, instance_id, g_instance_offset++};
    aclshmem_ctx->instance_ptr = new aclshmem_instance(aclshmem_ctx);

    // add aclshmem_instance_ctx into ctx_domain
    aclshmem_ctx_domain[instance_id] = aclshmem_ctx;

    // update aclshmem_ctx_offset
    aclshmem_ctx_offset[aclshmem_ctx->offset * 2] = aclshmem_ctx->id;
    aclshmem_ctx_offset[aclshmem_ctx->offset * 2 + 1] = aclshmem_ctx->offset;

    // set aclshmem_instance_ctx as g_instance_ctx;
    g_instance_ctx = *(aclshmem_ctx);

    return ACLSHMEM_SUCCESS;
}

int aclshmem_instance_ctx_destory(uint64_t instance_id)
{
    // set default_ctx as g_instance_ctx;
    g_instance_ctx = default_ctx;

    // erase aclshmem_instance_ctx from ctx_domain
    aclshmem_ctx_domain.erase(instance_id);

    return ACLSHMEM_SUCCESS;
}

aclshmem_instance_ctx* aclshmem_instance_ctx_get()
{
    return &g_instance_ctx;
}

int aclshmem_instance_ctx_set(uint64_t instance_id)
{
    if (aclshmem_ctx_domain.find(instance_id) != aclshmem_ctx_domain.end()) {
        g_instance_ctx = *(aclshmem_ctx_domain[instance_id]);
        return ACLSHMEM_SUCCESS;
    }
    printf("aclshmem_instance_ctx_set failed ! Can't find %lu instance !\n", instance_id);
    return ACLSHMEM_INNER_ERROR;
}

int32_t aclshmem_instance_port_selection(aclshmemx_init_attr_t *attributes)
{
    const char* env_port_range = std::getenv("MULTI_INSTANCE_PORT_RANGE");
    if (env_port_range == nullptr) {
        SHM_LOG_ERROR("The environment variable MULTI_INSTANCE_PORT_RANGE is not set.");
        return ACLSHMEM_INVALID_VALUE;
    }
    std::string env_port_range_str(env_port_range);
    std::size_t pos = env_port_range_str.find(':');
    if (pos == std::string::npos) {
        SHM_LOG_ERROR("MULTI_INSTANCE_PORT_RANGE format should be start_port:end_port");
        return ACLSHMEM_INVALID_VALUE;
    }

    uint16_t start_port = static_cast<uint16_t>(std::stoi(env_port_range_str.substr(0, pos)));
    uint16_t end_port = static_cast<uint16_t>(std::stoi(env_port_range_str.substr(pos + 1, env_port_range_str.size())));
    if (end_port < start_port) {
        SHM_LOG_ERROR("MULTI_INSTANCE_PORT_RANGE: start_port " << start_port << " exceeds end_port " << end_port);
        return ACLSHMEM_INVALID_VALUE;
    }

    int max_offset = end_port - start_port;

    uint64_t instance_id = g_instance_ctx.id;
    uint64_t offset = g_instance_ctx.offset;

    if (offset > max_offset) {
        SHM_LOG_ERROR("instance_id " << instance_id << " exceeds max_offset " << max_offset << " in default mode");
        return ACLSHMEM_INVALID_VALUE;
    }
    uint16_t port = start_port + offset;

    size_t ipport_len = 0;
    if (attributes->ip_port != nullptr) {
        std::string ip_port_str(attributes->ip_port);
        std::size_t pos = ip_port_str.find(':', ip_port_str.find(':') + 1);

        if (pos == std::string::npos) {
            SHM_LOG_ERROR("ip_port format should be ip:port");
            return ACLSHMEM_INVALID_VALUE;
        }
        uint16_t input_port = static_cast<uint16_t>(std::stoi(ip_port_str.substr(pos + 1, ip_port_str.size())));
        if (input_port != 0) {
            SHM_LOG_ERROR("input_port must be 0 in default mode, but input_port is " << input_port);
            return ACLSHMEM_INVALID_VALUE;
        }

        std::string instance_ipport = ip_port_str.substr(0, pos) + ":" + std::to_string(port);
        ipport_len = std::min(instance_ipport.size(), static_cast<std::size_t>(ACLSHMEM_MAX_IP_PORT_LEN - 1));
        std::copy_n(instance_ipport.c_str(), ipport_len, attributes->ip_port);

        if (instance_ipport[0] == '\0') {
            SHM_LOG_ERROR("my_rank:" << attributes->my_pe << " instance ipport is nullptr!");
            return ACLSHMEM_INVALID_VALUE;
        }
    } else {
        SHM_LOG_WARN("init with my_rank:" << attributes->my_pe << " ip_port is nullptr!");
    }

    attributes->ip_port[ipport_len] = '\0';

    return ACLSHMEM_SUCCESS;
}

int32_t aclshmemx_init_attr(aclshmemx_bootstrap_t bootstrap_flags, aclshmemx_init_attr_t *attributes)
{
    int32_t ret;
    // config init
    SHM_ASSERT_RETURN(attributes != nullptr, ACLSHMEM_INVALID_PARAM);
    ACLSHMEM_CHECK_RET(aclshmemx_set_log_level(aclshmem_log::ERROR_LEVEL));
    ACLSHMEM_CHECK_RET(check_attr(attributes), "An error occurred while checking the initialization attributes. Please check the initialization parameters.");
    ACLSHMEM_CHECK_RET(version_compatible(), "ACLSHMEM Version mismatch.");
    ACLSHMEM_CHECK_RET(aclshmemi_options_init());

    // global meta init
    ACLSHMEM_CHECK_RET(aclshmemi_device_meta_init());

    // multi-instance init
    if (attributes->instance_id != 0) {
        // create ctx
        aclshmem_instance_ctx_create(attributes->instance_id);

        // aclshmem_instance port selection
        aclshmem_instance *inst = (aclshmem_instance *)(g_instance_ctx.instance_ptr);
        ACLSHMEM_CHECK_RET(aclshmem_instance_port_selection(attributes));

        // aclshmem_instance set attr
        ACLSHMEM_CHECK_RET(inst->set_attr(attributes));

        // aclshmem_instance modules init
        ACLSHMEM_CHECK_RET(aclshmem_instance_bootstrap_init(bootstrap_flags, attributes, &inst->boot_handle));
        ACLSHMEM_CHECK_RET(aclshmem_instance_state_init_attr(attributes, &inst->state));

        ACLSHMEM_CHECK_RET(inst->instance_init());
        ACLSHMEM_CHECK_RET(inst->memory_manager_init());
        ACLSHMEM_CHECK_RET(inst->team_init());
        ACLSHMEM_CHECK_RET(inst->sync_init());
        inst->state.is_aclshmem_initialized = true;
        ACLSHMEM_CHECK_RET(inst->update_device_state());
        ACLSHMEM_CHECK_RET(inst->barrier_all());

        // Set global aclshmem_ctx_offset to device
        ACLSHMEM_CHECK_RET(aclrtMemcpy(
            (void *)(SVM_END_ADDR - GLOBAL_META_SIZE), 
            aclshmem_ctx_offset.size() * sizeof(uint64_t),
            aclshmem_ctx_offset.data(),
            aclshmem_ctx_offset.size() * sizeof(uint64_t),
            ACL_MEMCPY_HOST_TO_DEVICE));

        return ACLSHMEM_SUCCESS;
    }

    attributes->instance_id = 0;
#if defined(BACKEND_HYBM)
    SHM_LOG_INFO("The current backend is HYBM.");
    ACLSHMEM_CHECK_RET(bootstrap_flags != ACLSHMEMX_INIT_WITH_DEFAULT, "The current backend is MF, and the value of bootstrap_flags only supports SHMEMX_INIT_WITH_DEFAULT.", ACLSHMEM_INVALID_PARAM);
    init_manager = new aclshmemi_init_hybm(attributes, attributes->ip_port, &g_state);
#else
    // shmem basic init
    SHM_LOG_INFO("The current backend is ACLSHMEM default.");
    // bootstrap init
    ACLSHMEM_CHECK_RET(aclshmemi_bootstrap_init(bootstrap_flags, attributes));
    init_manager = new aclshmemi_init_default(attributes, &g_state);
#endif
    ACLSHMEM_CHECK_RET(aclshmemi_state_init_attr(attributes));
    ACLSHMEM_CHECK_RET(init_manager->init_device_state());
    ACLSHMEM_CHECK_RET(init_manager->reserve_heap());
    ACLSHMEM_CHECK_RET(init_manager->transport_init());
    ACLSHMEM_CHECK_RET(init_manager->setup_heap());

    // shmem submodules init
    ACLSHMEM_CHECK_RET(memory_manager_initialize(g_state.heap_base, g_state.heap_size));
#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
    if (check_support_d2h()) {
        ACLSHMEM_CHECK_RET(init_manager->reserve_heap(HOST_SIDE));
    }
#endif
    ACLSHMEM_CHECK_RET(aclshmemi_team_init(g_state.mype, g_state.npes));
    ACLSHMEM_CHECK_RET(aclshmemi_sync_init());
    g_state.is_aclshmem_initialized = true;
    ACLSHMEM_CHECK_RET(update_device_state());
    ACLSHMEM_CHECK_RET(aclshmemi_control_barrier_all());

    SHM_LOG_INFO("The ACLSHMEM pe: " << aclshmem_my_pe() << " init success.");
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmem_finalize(uint64_t instance_id)
{
    // When aclshmem_finalize, first set context; otherwise,we will finalize unknown instance
    aclshmem_instance_ctx_set(instance_id);

    if (instance_id != 0) {
        if (aclshmem_ctx_domain.find(instance_id) != aclshmem_ctx_domain.end()) {
            aclshmem_instance *inst = (aclshmem_instance *)(aclshmem_ctx_domain[instance_id]->instance_ptr);

            uint32_t local_rank = inst->get_rank_id();
            SHM_LOG_INFO("The instance : " << instance_id << ", PE: " << local_rank << " begins to finalize.");
            if (inst != nullptr && inst->state.is_aclshmem_initialized == true) {
                // shmem submodules finalize
                ACLSHMEM_CHECK_RET(inst->sync_finalize());
                ACLSHMEM_CHECK_RET(inst->team_finalize());
                ACLSHMEM_CHECK_RET(inst->memory_manager_finalize());

                // shmem instance finalize
                ACLSHMEM_CHECK_RET(inst->instance_finalize());
                aclshmem_instance_bootstrap_finalize(&inst->boot_handle);
            }
            delete inst;
            SHM_LOG_INFO("The instance : " << instance_id << ", PE: " << local_rank << " finalize success.");

            aclshmem_instance_ctx_destory(instance_id);
            return ACLSHMEM_SUCCESS;
        }
        else {
            SHM_LOG_ERROR("The instance : " << instance_id << " is invalid, finalize failed !");
            return ACLSHMEM_INNER_ERROR;
        }
    }
    SHM_LOG_INFO("The pe: " << aclshmem_my_pe() << " begins to finalize.");
    // shmem submodules finalize
    ACLSHMEM_CHECK_RET(aclshmemi_team_finalize());
    if (init_manager == nullptr) {
        SHM_LOG_INFO("init_manager is null finalize success.");
        g_state.is_aclshmem_initialized = false;
        return ACLSHMEM_SUCCESS;
    }
    // shmem basic finalize
    ACLSHMEM_CHECK_RET(init_manager->remove_heap());
    ACLSHMEM_CHECK_RET(init_manager->transport_finalize());
    ACLSHMEM_CHECK_RET(init_manager->release_heap());
#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
    if (check_support_d2h()) {
        ACLSHMEM_CHECK_RET(init_manager->remove_heap(HOST_SIDE));
        ACLSHMEM_CHECK_RET(init_manager->release_heap(HOST_SIDE));
    }
#endif
    ACLSHMEM_CHECK_RET(init_manager->finalize_device_state());
    delete init_manager;
    init_manager = nullptr;
    if (g_state_host.default_stream != nullptr) {
      ACLSHMEM_CHECK_RET(aclrtSynchronizeStream(g_state_host.default_stream));
      ACLSHMEM_CHECK_RET(aclrtDestroyStream(g_state_host.default_stream));
      g_state_host.default_stream = nullptr;
    }
#ifdef BACKEND_HYBM
    memory_manager_destroy();
#else
    aclshmemi_bootstrap_finalize();
#endif
    SHM_LOG_INFO("The pe: " << aclshmem_my_pe() << " finalize success.");
    g_state.is_aclshmem_initialized = false;
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmem_instance_init_attr(int *instance_id, aclshmemx_bootstrap_t bootstrap_flags, aclshmemx_init_attr_t *attributes)
{
    int32_t ret;
    // config init
    SHM_ASSERT_RETURN(attributes != nullptr, ACLSHMEM_INVALID_PARAM);
    ACLSHMEM_CHECK_RET(aclshmemx_set_log_level(aclshmem_log::ERROR_LEVEL));
    ACLSHMEM_CHECK_RET(check_attr(attributes), "An error occurred while checking the initialization attributes. Please check the initialization parameters.");
    ACLSHMEM_CHECK_RET(version_compatible(), "ACLSHMEM Version mismatch.");
    ACLSHMEM_CHECK_RET(aclshmemi_options_init());

    // global meta init
    ACLSHMEM_CHECK_RET(aclshmemi_device_meta_init());

    // instance_config_init
    *instance_id = g_instance_counter;
    aclshmem_instance *inst = new aclshmem_instance(g_instance_counter, attributes->my_pe, attributes->n_pes);
    g_instance_map[g_instance_counter++] = inst;

    // multi-instance port selection
    ACLSHMEM_CHECK_RET(aclshmem_instance_port_selection(attributes));

    // multi-instance set_attr
    attributes->instance_id = *instance_id;
    ACLSHMEM_CHECK_RET(inst->set_attr(attributes));

    // shmem instance init
    ACLSHMEM_CHECK_RET(aclshmem_instance_bootstrap_init(bootstrap_flags, attributes, &inst->boot_handle));
    ACLSHMEM_CHECK_RET(aclshmem_instance_state_init_attr(attributes, &inst->state));
    ACLSHMEM_CHECK_RET(inst->instance_init());
    ACLSHMEM_CHECK_RET(inst->memory_manager_init());
    ACLSHMEM_CHECK_RET(inst->team_init());
    ACLSHMEM_CHECK_RET(inst->sync_init());
    inst->state.is_aclshmem_initialized = true;
    ACLSHMEM_CHECK_RET(inst->update_device_state());
    ACLSHMEM_CHECK_RET(inst->barrier_all());

    // shmem submodules init
#ifdef HAS_ACLRT_MEM_FABRIC_HANDLE
    if (check_support_d2h()) {
        ACLSHMEM_CHECK_RET(init_manager->reserve_heap(HOST_SIDE));
    }
#endif

    // shmem instance global control
    g_instance_heap_base[2 * inst->get_instance_id()] = (uint64_t)inst->state.heap_base;
    g_instance_heap_base[2 * inst->get_instance_id() + 1] = (uint64_t)inst->state.heap_base + (uint64_t)inst->state.heap_size;
    ACLSHMEM_CHECK_RET(aclrtMemcpy(
            (void *)(SVM_END_ADDR - GLOBAL_META_SIZE), 
            g_instance_heap_base.size() * sizeof(uint64_t),
            g_instance_heap_base.data(),
            g_instance_heap_base.size() * sizeof(uint64_t),
            ACL_MEMCPY_HOST_TO_DEVICE));

    SHM_LOG_INFO("SHMEM init Instance " << instance_id << " success.");
    return ACLSHMEM_SUCCESS;
}

int32_t aclshmem_instance_finalize(int instance_id)
{
    aclshmem_instance *inst = g_instance_map[instance_id];
    uint32_t local_rank = inst->get_rank_id();
    SHM_LOG_INFO("The instance : " << instance_id << ", PE: " << local_rank << " begins to finalize.");

    if (inst->state.is_aclshmem_initialized == true) {
        // shmem submodules finalize
        ACLSHMEM_CHECK_RET(inst->sync_finalize());
        ACLSHMEM_CHECK_RET(inst->team_finalize());
        ACLSHMEM_CHECK_RET(inst->memory_manager_finalize());

        // shmem instance finalize
        ACLSHMEM_CHECK_RET(inst->instance_finalize());
        aclshmem_instance_bootstrap_finalize(&inst->boot_handle);
    }

    g_instance_map.erase(instance_id);
    delete inst;

    // shmem meta finalize
    if (!g_state.is_aclshmem_initialized && g_instance_map.empty()) {
        ACLSHMEM_CHECK_RET(aclshmemi_device_meta_finalize());
    }

    SHM_LOG_INFO("The instance : " << instance_id << ", PE: " << local_rank << " finalize success.");
    return ACLSHMEM_SUCCESS;
}

void aclshmem_info_get_version(int *major, int *minor)
{
    SHM_ASSERT_RET_VOID(major != nullptr && minor != nullptr);
    *major = ACLSHMEM_MAJOR_VERSION;
    *minor = ACLSHMEM_MINOR_VERSION;
}

void aclshmem_info_get_name(char *name)
{
    SHM_ASSERT_RET_VOID(name != nullptr);
    std::ostringstream oss;
    oss << "ACLSHMEM v" << ACLSHMEM_VENDOR_MAJOR_VER << "." << ACLSHMEM_VENDOR_MINOR_VER << "." << ACLSHMEM_VENDOR_PATCH_VER;
    auto version_str = oss.str();
    size_t i;
    for (i = 0; i < ACLSHMEM_MAX_NAME_LEN - 1 && version_str[i] != '\0'; i++) {
        name[i] = version_str[i];
    }
    name[i] = '\0';
}

int32_t aclshmemi_get_uniqueid_default(aclshmemx_uniqueid_t *uid)
{
    int status = 0;
    ACLSHMEM_CHECK_RET(aclshmemi_options_init(), "Bootstrap failed during the preloading step.");
    ACLSHMEM_CHECK_RET(aclshmemi_bootstrap_pre_init(ACLSHMEMX_INIT_WITH_UNIQUEID, &g_boot_handle), "Get uniqueid failed during the bootstrap preloading step.");

    if (g_boot_handle.pre_init_ops) {
        ACLSHMEM_CHECK_RET(g_boot_handle.pre_init_ops->get_unique_id((void *)uid), "Get uniqueid failed during the get uniqueid step.");
    } else {
        SHM_LOG_ERROR("Pre_init_ops is empty, unique_id cannot be obtained.");
        status = ACLSHMEM_INVALID_PARAM;
    }

    return (status);
}

int32_t aclshmemx_get_uniqueid(aclshmemx_uniqueid_t *uid){
    aclshmemx_set_log_level(aclshmem_log::ERROR_LEVEL);
    *uid = ACLSHMEM_UNIQUEID_INITIALIZER;
#ifdef BACKEND_HYBM
    ACLSHMEM_CHECK_RET(aclshmemi_get_uniqueid_hybm(uid), "shmem_get_uniqueid failed, backend: hybm");
#else
    ACLSHMEM_CHECK_RET(aclshmemi_get_uniqueid_default(uid), "aclshmemx_get_uniqueid failed, backend: default");
#endif
    return ACLSHMEM_SUCCESS;

}

int32_t aclshmemi_get_uniqueid_static_magic(aclshmemx_uniqueid_t *uid, bool is_root) {
    aclshmemx_set_log_level(aclshmem_log::ERROR_LEVEL);
    *uid = ACLSHMEM_UNIQUEID_INITIALIZER;
    int status = 0;
    ACLSHMEM_CHECK_RET(aclshmemi_options_init(), "Bootstrap failed during the preloading step.");
    ACLSHMEM_CHECK_RET(aclshmemi_bootstrap_pre_init(ACLSHMEMX_INIT_WITH_UNIQUEID, &g_boot_handle), "Get uniqueid failed during the bootstrap preloading step.");

    if (g_boot_handle.pre_init_ops) {
        ACLSHMEM_CHECK_RET(g_boot_handle.pre_init_ops->get_unique_id_static_magic((void *)uid, is_root), "Get uniqueid failed during the get uniqueid step.");
    } else {
        SHM_LOG_ERROR("Pre_init_ops is empty, unique_id cannot be obtained.");
        status = ACLSHMEM_INVALID_PARAM;
    }
    return ACLSHMEM_SUCCESS;
}


int32_t aclshmemx_set_log_level(int level)
{
    // use env first, input level secondly, user may change level from env instead call func
    const char *in_level = std::getenv("ACLSHMEM_LOG_LEVEL");
    if (in_level != nullptr) {
        auto tmp_level = std::string(in_level);
        if (tmp_level == "DEBUG") {
            level = aclshmem_log::DEBUG_LEVEL;
        } else if (tmp_level == "INFO") {
            level = aclshmem_log::INFO_LEVEL;
        } else if (tmp_level == "WARN") {
            level = aclshmem_log::WARN_LEVEL;
        } else if (tmp_level == "ERROR") {
            level = aclshmem_log::ERROR_LEVEL;
        } else if (tmp_level == "FATAL") {
            level = aclshmem_log::FATAL_LEVEL;
        }
    }

    return aclshmem_log::aclshmem_out_logger::Instance().set_log_level(static_cast<aclshmem_log::log_level>(level));
}

int32_t aclshmemx_set_conf_store_tls(bool enable, const char *tls_info, const uint32_t tls_info_len)
{
#ifdef BACKEND_HYBM
    return shm::store::StoreFactory::SetTlsInfo(enable, tls_info, tls_info_len);
#else
    return ACLSHMEM_SUCCESS;
#endif
}

void aclshmem_rank_exit(int status)
{
    SHM_LOG_DEBUG("aclshmem_rank_exit is work ,status: " << status);
    exit(status);
}

int32_t aclshmemx_set_config_store_tls_key(const char *tls_pk, const uint32_t tls_pk_len,
    const char *tls_pk_pw, const uint32_t tls_pk_pw_len, const aclshmem_decrypt_handler decrypt_handler)
{
#ifdef BACKEND_HYBM
    return shm::store::StoreFactory::SetTlsPkInfo(tls_pk, tls_pk_len, tls_pk_pw, tls_pk_pw_len, decrypt_handler);
#else
    return ACLSHMEM_SUCCESS;
#endif
}

int32_t aclshmemx_set_extern_logger(void (*func)(int level, const char *msg))
{
    return ACLSHMEM_SUCCESS;
}

void aclshmem_global_exit(int status)
{
#ifdef BACKEND_HYBM
    init_manager->aclshmemi_global_exit(status);
#else
#endif
}