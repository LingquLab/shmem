/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <cstdlib>
#include <string>
#include <vector>
#include <fstream>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <iomanip>
#include <sys/file.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <algorithm>

#include "utils.h"
#include "param.h"

#include "acl/acl.h"
#include "shmem.h"
#include "multi_instance_kernel.h"

int g_npus = 8;
const char *ipport = "tcp://127.0.0.1:8998";
int f_rank = 0;
int f_npu = 0;

constexpr int64_t SYNC_FLAG_INTERVAL = 16;
constexpr int64_t GVA_BUFF_MAX_SIZE = 100 * 1024 * 1024;
constexpr uint32_t DATA_SIZE_THRESHOLD = 2097152;
constexpr uint32_t BLOCK_NUM_SMALL_DATA = 8;
constexpr uint32_t BLOCK_NUM_LARGE_DATA = 16;
static char g_ipport[ACLSHMEM_MAX_IP_PORT_LEN] = {0};

aclshmemx_uniqueid_t default_flag_uid;
int32_t test_set_attr(int32_t my_pe, int32_t n_pes, uint64_t local_mem_size, const char *ip_port,
                       aclshmemx_init_attr_t *attributes)
{
    size_t ip_len = 0;
    if (ip_port != nullptr) {
        ip_len = std::min(strlen(ip_port), sizeof(g_ipport) - 1);

        std::copy_n(ip_port, ip_len, attributes->ip_port);
        if (attributes->ip_port[0] == '\0') {
            return ACLSHMEM_INVALID_VALUE;
        }
    }

    int attr_version = (1 << 16) + sizeof(aclshmemx_init_attr_t);
    attributes->my_pe = my_pe;
    attributes->n_pes = n_pes;
    attributes->ip_port[ip_len] = '\0';
    attributes->local_mem_size = local_mem_size;
    attributes->option_attr = {attr_version, ACLSHMEM_DATA_OP_MTE, DEFAULT_TIMEOUT, 
                               DEFAULT_TIMEOUT, DEFAULT_TIMEOUT};
    attributes->comm_args = reinterpret_cast<void *>(&default_flag_uid);
    aclshmemx_uniqueid_t *uid_args = (aclshmemx_uniqueid_t *)(attributes->comm_args);
    uid_args->my_pe = my_pe;
    uid_args->n_pes = n_pes;

    return ACLSHMEM_SUCCESS;
}

template <class T>
int group_all_gather(int instance_id)
{
    // ACLStream init
    int status = 0;
    aclrtStream stream = nullptr;
    status = aclrtCreateStream(&stream);

    // Prepare Kernel need
    uint64_t fftsAddr = util_get_ffts_config();

    int case_num = 24;
    std::vector<uint32_t> test_cases = {};
    for (int i = 0; i < case_num; i++) {
        int data_len = 16 * (1 << i);
        test_cases.push_back(data_len);
    }

    std::ofstream outFile("./result.csv");
    if (!outFile.is_open()) {
        std::cerr << "错误：无法创建文件！" << std::endl;
        return 1;
    }
    outFile << "M,N,Time(us)\n";

    int rank_id = aclshmem_instance_my_pe(instance_id);
    int n_ranks = aclshmem_instance_n_pes(instance_id);

    // magic is used to sync.
    int magic = 1;

    for (int i = 0; i < test_cases.size(); i++) {
        if (aclshmem_instance_my_pe(instance_id) == 0) {
            printf("Instance %d, Case: %d Started. \n", instance_id, test_cases[i]);
        }

        uint32_t trans_size = test_cases[i];

        uint32_t BLOCK_NUM = 8;
        //  Small data kernel needs 8 AIV core, Big data kernel needs 16 AIV.
        if (trans_size * sizeof(T) < DATA_SIZE_THRESHOLD) {
            BLOCK_NUM = BLOCK_NUM_SMALL_DATA;
        } else {
            BLOCK_NUM = BLOCK_NUM_LARGE_DATA;
        }

        // Host Data Prepare
        uint8_t *input_host;
        aclrtMallocHost(reinterpret_cast<void**>(&input_host), trans_size * sizeof(T));
        std::string inputFile = "../../examples/multi_instance/golden/allgather_" + std::to_string(trans_size)
            + "_" + std::to_string(n_ranks) + "/input_gm_" + std::to_string(rank_id) + ".bin";
        ReadFile(inputFile, input_host, trans_size * sizeof(T));

        T *output_host;
        size_t output_size = n_ranks * trans_size * sizeof(T);
        status = aclrtMallocHost(reinterpret_cast<void**>(&output_host), output_size);

        T *golden_host;
        status = aclrtMallocHost(reinterpret_cast<void**>(&golden_host), output_size);
        std::string goldenFile = "../../examples/multi_instance/golden/allgather_" + std::to_string(trans_size)
            + "_" + std::to_string(n_ranks) + "/golden.bin";
        ReadFile(goldenFile, golden_host, n_ranks * trans_size * sizeof(T));

        // Kernel Input Prepare
        void *input_ptr;
        aclrtMalloc(&input_ptr, trans_size * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemcpy(input_ptr, trans_size * sizeof(T), input_host, trans_size * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);

        void *output_ptr;
        aclrtMalloc(&output_ptr, trans_size * n_ranks * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST);

        // sync Buffer + data Buffer
        int aiv_num = BLOCK_NUM;
        void *ptr = aclshmem_ms_malloc(instance_id, aiv_num * SYNC_FLAG_INTERVAL * sizeof(T) + GVA_BUFF_MAX_SIZE / sizeof(T));

        // AllGather
        int PERF_TIMES = 50;
        for (int zz = 0; zz < PERF_TIMES; zz++) {
            magic++;
            group_allgather<T>(BLOCK_NUM, stream, fftsAddr, 
                (uint8_t *)input_ptr, (uint8_t *)output_ptr, (uint8_t *)ptr, trans_size, magic * 1024, instance_id);
        }
        status = aclrtSynchronizeStream(stream);

        // Kernel Output
        status = aclrtMemcpy(output_host, output_size, output_ptr, output_size, ACL_MEMCPY_DEVICE_TO_HOST);

        // Result Check
        for (int zz = 0; zz < n_ranks * trans_size; zz++) {
            if (static_cast<float>(output_host[zz]) != static_cast<float>(golden_host[zz])) {
                std::cout << static_cast<float>(output_host[zz]) << " != " << static_cast<float>(golden_host[zz])
                          << ", trans_size is : " << trans_size << ", idx is: " << zz
                          << ", rank_id is: "<< rank_id << std::endl;
                std::exit(EXIT_FAILURE);
            }
        }

        // Host Ptr Free
        status = aclrtFreeHost(golden_host);
        status = aclrtFreeHost(output_host);
        status = aclrtFreeHost(input_host);
        
        aclshmem_ms_free(instance_id, ptr);
        aclrtFree(output_ptr);
        aclrtFree(input_ptr);

        outFile << 1 << "," << trans_size << "," << " " << "\n";

        if (aclshmem_instance_my_pe(instance_id) == 0) {
            printf("Instance %d, Case: %d Finised !! Result Correct !!. \n", instance_id, test_cases[i]);
        }
    }

    outFile.close();

    status = aclrtDestroyStream(stream);
    return status;
}

int main(int argc, char *argv[])
{
    int status = 0;
    int n_ranks = atoi(argv[INDEX1]);
    int rank_id = atoi(argv[INDEX2]);
    ipport = argv[INDEX3];

    // Acl && Shmem init
    int32_t device_id = rank_id % g_npus + f_npu;
    status = aclInit(nullptr);
    status = aclrtSetDevice(device_id);

    uint64_t local_mem_size = 1024UL * 1024UL * 1024;

    // ### Instance 0 Init
    int inst0_id;
    std::vector<int> inst0_devices = {0, 1, 2, 3, 4, 5, 6, 7};
    if (std::find(inst0_devices.begin(), inst0_devices.end(), device_id) != inst0_devices.end()) {
        ipport = "tcp://127.0.0.1:0"; // port must be 0 in default mode
        aclshmemx_init_attr_t inst0_attr;
        int local_rank_id = std::distance(inst0_devices.begin(), 
                                          std::find(inst0_devices.begin(), inst0_devices.end(), device_id));
        status = test_set_attr(local_rank_id, inst0_devices.size(), local_mem_size, ipport, &inst0_attr);
        status = aclshmem_instance_init_attr(&inst0_id, ACLSHMEMX_INIT_WITH_DEFAULT, &inst0_attr);

        void *ptr = aclshmem_ms_malloc(inst0_id, 1024);
        aclshmem_ms_free(inst0_id, ptr);

        printf("Instance %d malloc and free success ! \n", inst0_id);

        void *calloc_ptr = aclshmem_ms_calloc(inst0_id, 2, 1024);
        aclshmem_ms_free(inst0_id, calloc_ptr);

        printf("Instance %d calloc and free success ! \n", inst0_id);

        status = group_all_gather<int>(inst0_id);
    }

    sleep(3);
    
    // ### Instance 1 Init
    int inst1_id;
    std::vector<int> inst1_devices = {1, 3, 5, 7};
    if (std::find(inst1_devices.begin(), inst1_devices.end(), device_id) != inst1_devices.end()) {
        ipport = "tcp://127.0.0.1:0"; // port must be 0 in default mode
        aclshmemx_init_attr_t inst1_attr;
        int local_rank_id = std::distance(inst1_devices.begin(), 
                                          std::find(inst1_devices.begin(), inst1_devices.end(), device_id));
        status = test_set_attr(local_rank_id, inst1_devices.size(), local_mem_size, ipport, &inst1_attr);
        status = aclshmem_instance_init_attr(&inst1_id, ACLSHMEMX_INIT_WITH_DEFAULT, &inst1_attr);

        void *ptr = aclshmem_ms_malloc(inst1_id, 1024);
        aclshmem_ms_free(inst1_id, ptr);

        printf("Instance %d malloc and free success ! \n", inst1_id);

        void *calloc_ptr = aclshmem_ms_calloc(inst1_id, 2, 1024);
        aclshmem_ms_free(inst1_id, calloc_ptr);

        printf("Instance %d calloc and free success ! \n", inst1_id);

        status = group_all_gather<int>(inst1_id);
    }

    // do something on multi-stream
    sleep(3);

    // ### Instance 1 Finalize
    if (std::find(inst1_devices.begin(), inst1_devices.end(), device_id) != inst1_devices.end()) {
        status = aclshmem_instance_finalize(inst1_id);
    }

    // ### Instance 0 Finalize
    if (std::find(inst0_devices.begin(), inst0_devices.end(), device_id) != inst0_devices.end()) {
        status = aclshmem_instance_finalize(inst0_id);
    }

    status = aclrtResetDevice(device_id);
    status = aclFinalize();
    if (status) {
        std::exit(EXIT_FAILURE);
    }

    std::cout << "[SUCCESS] demo run success in rank " << rank_id << std::endl;
    return 0;
}