/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_HOST_TYPES_H
#define SHMEMI_HOST_TYPES_H

#include <stdlib.h>
#include <iostream>
#include <vector>

#define ACLSHMEM_MAX_TRANSPORT_NUM 16

#include "host_device/shmem_common_types.h"
#define ACLSHMEM_MAX_HANDLE_IP_PORT_LEN 64

#define DEFAULT_MY_PE (-1)
#define DEFAULT_N_PES (-1)

// device_host_state_initializer
#define ACLSHMEM_DEVICE_HOST_STATE_INITIALIZER                                                      \
    {                                                                                               \
        (1 << 16) + sizeof(aclshmem_device_host_state_t),   /* version */                           \
        (DEFAULT_MY_PE),                                    /* mype */                              \
        (DEFAULT_N_PES),                                    /* npes */                              \
        NULL,                                               /* heap_base */                         \
        NULL,                                               /* host_heap_base */                    \
        NULL,                                               /* p2p_device_heap_base */              \
        NULL,                                               /* rdma_device_heap_base */             \
        NULL,                                               /* sdma_device_heap_base */             \
        NULL,                                               /* p2p_heap_host_base */                \
        NULL,                                               /* rdma_heap_host_base */               \
        NULL,                                               /* sdma_heap_host_base */               \
        {},                                                 /* topo_list */                         \
        SIZE_MAX,                                           /* heap_size */                         \
        {NULL},                                             /* team_pools */                        \
        0,                                                  /* sync_pool */                         \
        0,                                                  /* sync_counter */                      \
        0,                                                  /* core_sync_pool */                    \
        0,                                                  /* core_sync_counter */                 \
        false,                                              /* aclshmem_is_aclshmem_initialized */  \
        false,                                              /* aclshmem_is_aclshmem_created */      \
        {0, 16 * 1024, 0},                                  /* aclshmem_mte_config */               \
        0,                                                  /* qp_info */                           \
    }

// bootstrap_handle_initializer
#define ACLSHMEM_BOOTSTARP_HANDLE_INITIALIZER                                           \
    {                                                                                   \
        (DEFAULT_MY_PE),                            /* mype */                          \
        (DEFAULT_N_PES),                            /* npes */                          \
        NULL,                                       /* bootstrap_state */               \
        NULL,                                       /* finalize */                      \
        NULL,                                       /* allgather */                     \
        NULL,                                       /* barrier */                       \
        NULL,                                       /* alltoall */                      \
        NULL,                                       /* global_exit */                   \
        NULL,                                       /* pre_init_ops */                  \
        false,                                      /* is_bootstraped */                \
        {0},                                        /* ipport */                        \
        false,                                      /* use_attr_ipport */               \
    }

typedef struct aclshmemi_bootstrap_attr {
    aclshmemi_bootstrap_attr() : initialize_mf(0), mpi_comm(NULL), uid_args(NULL)
    {}
    int initialize_mf;
    void *mpi_comm;
    void *mete_data;
    void *uid_args;
} aclshmemi_bootstrap_attr_t;

typedef struct aclshmemi_bootstrap_init_ops {
    void *cookie;
    int (*get_unique_id)(void *cookit);
    int (*get_unique_id_static_magic)(void *uid_info, bool is_root);
} aclshmemi_bootstrap_init_ops_t;

typedef struct aclshmemi_bootstrap_handle {
    int32_t     mype, npes;
    void        *bootstrap_state;

    int (*finalize)(aclshmemi_bootstrap_handle *boot_handle);
    int (*allgather)(const void *sendbuf, void *recvbuf, int size, aclshmemi_bootstrap_handle *boot_handle);
    int (*barrier)(aclshmemi_bootstrap_handle *boot_handle);
    int (*alltoall)(const void *sendbuf, void *recvbuf, int size, aclshmemi_bootstrap_handle *boot_handle);
    void (*global_exit)(int status);
    aclshmemi_bootstrap_init_ops_t *pre_init_ops;
    bool is_bootstraped = false;
    char ipport[ACLSHMEM_MAX_HANDLE_IP_PORT_LEN];
    bool use_attr_ipport = false;
} aclshmemi_bootstrap_handle_t;

typedef struct aclshmemi_bootstrap_mpi_options {
    // TBD
} aclshmemi_bootstrap_mpi_options_t;

typedef struct aclshmemi_bootstrap_uid_options {
    // TBD
} aclshmemi_bootstrap_uid_options_t;

typedef struct aclshmemi_transport_pe_info {
    int32_t     pe;
    int32_t     dev_id;
    int64_t     server_id;
    int64_t     superpod_id;
} aclshmemi_transport_pe_info_t;

typedef struct aclshmemi_transport {
    // control plane
    int (*can_access_peer)(int *access, aclshmemi_transport_pe_info_t *peer_info,
                            aclshmemi_transport_pe_info_t *my_info, struct aclshmemi_transport *t);
    int (*connect_peers)(struct aclshmemi_transport *t, int *selected_dev_ids,
                            int num_selected_devs, aclshmem_device_host_state_t *g_state);
    int (*finalize)(struct aclshmemi_transport *t,
                        aclshmem_device_host_state_t *g_state);

    // data plane, TBD
    void (*rma)(struct aclshmemi_transport *t, int32_t type, void *dst, void *src, size_t size, int32_t pe);
    void (*amo)(struct aclshmemi_transport *t, int32_t type, void *dst, void *src, size_t size, int32_t pe);
    void (*quiet)(struct aclshmemi_transport *t);
    void (*fence)(struct aclshmemi_transport *t);
    int32_t     logical_dev_id;
    int32_t     dev_id;
} aclshmemi_transport_t;

typedef struct {
    int32_t pe, npes;

    aclshmemi_bootstrap_mpi_options_t mpi_options;
    aclshmemi_bootstrap_uid_options_t uid_options;
    
    // other options
    bool rdma_enabled;
} aclshmemi_options_t;

// host only state
typedef struct {
    // typedef void *aclrtStream; as in https://www.hiascend.com/document/detail/zh/canncommercial/80RC3/apiref/appdevgapi/aclcppdevg_03_1355.html
    void *default_stream;
    // using TEventID = int8_t; as in https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/800alpha003/apiref/ascendcopapi/atlasascendc_api_07_0181.html
    int8_t default_event_id;
    uint32_t default_block_num;

    // topo
    int32_t *transport_map;                 /* npes * npes, 2D-Array, point-to-connectivity. */
    aclshmemi_transport_pe_info *pe_info;      /* All pe's host info, need to build transports. */

    aclshmemi_options_t options;

    aclshmemi_bootstrap_handle_t *boot_handle;
    aclshmemi_transport_t choosen_transports[ACLSHMEM_MAX_TRANSPORT_NUM];
    int32_t num_choosen_transport;
} aclshmemi_host_trans_state_t;

extern aclshmemi_bootstrap_handle_t g_boot_handle;
extern aclshmemi_host_trans_state_t g_host_state;

extern int g_instance_counter;
extern std::vector<uint64_t> g_instance_heap_base;

#endif // ACLSHMEMI_HOST_TYPES_H