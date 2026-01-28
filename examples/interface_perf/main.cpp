#include <iostream>
#include <string>
#include <string.h>
#include <errno.h>
#include <algorithm>

#include "acl/acl.h"

#include <kernel_operator.h>

#include "shmem.h"
#include "utils.h"

int g_npus = 8;
const char *ipport = "tcp://127.0.0.1:8998";
int f_npu = 0;

/* Device Code */
ACLSHMEM_DEVICE void cube_guard()
{
    using namespace AscendC;

#ifdef __DAV_C220_CUBE__
    LocalTensor<float> result;
    result.address_.logicPos = (uint8_t)TPosition::CO1;
    result.InitBuffer(0, 256);

    LocalTensor<half> left;
    left.address_.logicPos = (uint8_t)TPosition::A2;
    left.InitBuffer(0, 256);

    LocalTensor<half> right;
    right.address_.logicPos = (uint8_t)TPosition::B2;
    right.InitBuffer(0, 256);

    MmadParams param;
    param.m = 16;
    param.n = 16;
    param.k = 16;

    Mmad<float, half, half>(result, left, right, param);
#endif
}

extern "C" __global__ __aicore__ void interface_test_kernel(uint64_t fftsAddr, GM_ADDR dst, GM_ADDR src, GM_ADDR time_ptr)
{
    util_set_ffts_config(fftsAddr);

    cube_guard();

#ifdef __DAV_C220_VEC__
    int my_pe = aclshmem_my_pe();
    int n_pes = aclshmem_n_pes();

    __gm__ int *dst_gm = (__gm__ int *)dst;
    __gm__ int *src_gm = (__gm__ int *)src;
    __gm__ float *time_gm = (__gm__ float *)time_ptr;

    // Start timer
    uint64_t t11, t22;
    t11 = get_sys_cnt();

    // Test aclshmem_ptr
    __gm__ void *ptr;
    for (int i = 0; i < 10000; ++i) {
        ptr = aclshmem_ptr(src + i, (my_pe + 1) % n_pes);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    t22 = get_sys_cnt();

    // Cal Time Cost, copy to GM
    float time_us = (int32_t)(t22 - t11) * (float)(0.02);
    *((__gm__ float *)time_gm + AscendC::GetBlockIdx() * 64) = time_us;
#endif
}


/* Host Code */
void interface_test(uint32_t blockdim, void *stream, uint64_t fftsAddr, uint8_t *dst, uint8_t *src, uint8_t *time_ptr)
{
    interface_test_kernel<<<blockdim, nullptr, stream>>>(fftsAddr, dst, src, time_ptr);
}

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

int interface_perf(int pe, int n_pes)
{
    int status = 0;
    // Acl && Shmem init
    int32_t device_id = pe % g_npus + f_npu;
    status = aclInit(nullptr);
    status = aclrtSetDevice(device_id);

    aclrtStream stream = nullptr;
    status = aclrtCreateStream(&stream);

    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    aclshmemx_init_attr_t attributes;
    test_set_attr(pe, n_pes, local_mem_size, ipport, &attributes);
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);

    // Prepare FFTS address
    uint64_t fftsAddr = util_get_ffts_config();

    uint32_t BLOCK_NUM = 16;

    void *dst = aclshmem_malloc(1024);
    void *src = aclshmem_malloc(1024);

    void *time_ptr;
    status = aclrtMalloc((void **)&time_ptr, 1024 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);

    // device kernel launch
    int PERF_TIMES = 20;
    for (int id_ = 0; id_ < PERF_TIMES; id_++) {
        interface_test(BLOCK_NUM, stream, fftsAddr, (uint8_t *)dst, (uint8_t *)src, (uint8_t *)time_ptr);
    }
    status = aclrtSynchronizeStream(stream);

    // Result Check
    int32_t *src_host;
    status = aclrtMallocHost(reinterpret_cast<void **>(&src_host), 1024);

    int32_t *dst_host;
    status = aclrtMallocHost(reinterpret_cast<void **>(&dst_host), 1024);

    float *time_host;
    status = aclrtMallocHost(reinterpret_cast<void **>(&time_host), 1024 * sizeof(float));

    status = aclrtMemcpy(time_host, 1024 * sizeof(float), time_ptr, 1024 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    float average_time = 0.0f;
    for (int i = 0; i < BLOCK_NUM; i++) {
        average_time += *(time_host + i * 64);
    }
    average_time /= BLOCK_NUM;

    if (pe == 0) {
        std::cout << "Interface time: " << average_time << std::endl;
    }
    
    // De-Init
    status = aclrtFreeHost(time_host);
    status = aclrtFreeHost(dst_host);
    status = aclrtFreeHost(src_host);

    aclshmem_free(src);
    aclshmem_free(dst);

    status = aclshmem_finalize();
    status = aclrtDestroyStream(stream);
    status = aclrtResetDevice(device_id);
    status = aclFinalize();

    return status;
}


int main(int argc, char *argv[])
{
    int status = 0;
    int n_ranks = atoi(argv[1]);
    int rank_id = atoi(argv[2]);
    ipport = argv[3];
    g_npus = atoi(argv[4]);
    f_npu = atoi(argv[5]);

    std::cout << "n_ranks: " << n_ranks << ", rank_id: " << rank_id << std::endl;

    status = interface_perf(rank_id, n_ranks);

    if (status) {
        std::exit(EXIT_FAILURE);
    }
    std::cout << "[SUCCESS] demo run success in rank " << rank_id << std::endl;
    return 0;
}