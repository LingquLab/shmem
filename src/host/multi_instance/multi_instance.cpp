#include "multi_instance.h"

aclshmem_instance::aclshmem_instance(aclshmemx_init_attr_t *attributes) : aclshmem_instance(attributes->instance_id) {
    attribute_.my_pe = attributes->my_pe;
    attribute_.n_pes = attributes->n_pes;
    attribute_.instance_id = attributes->instance_id;

    attribute_.local_mem_size = attributes->local_mem_size;
    attribute_.option_attr = attributes->option_attr;
    attribute_.comm_args = attributes->comm_args;

    int ip_len = std::min(strlen(attributes->ip_port), sizeof(attribute_.ip_port) - 1);
    std::copy_n(attributes->ip_port, ip_len, attribute_.ip_port);
    attribute_.ip_port[ip_len] = '\0';

    if (attribute_.ip_port[0] == '\0') {
        SHM_LOG_ERROR("Instance " << attribute_.instance_id << " , my_rank:" << rank_id << " ip_port is nullptr!");
    }

    rank_id = attributes->my_pe;
    rank_size = attributes->n_pes;
}

int aclshmem_instance::instance_init() {
    init_manager = new aclshmemi_init_default(&attribute_, &state);
    ACLSHMEM_CHECK_RET(init_manager->bind_bootstrap_handle(&boot_handle));
    ACLSHMEM_CHECK_RET(init_manager->bind_transport_state(&transport_state));

    ACLSHMEM_CHECK_RET(init_manager->init_device_state(SVM_END_ADDR - GLOBAL_META_SIZE - (instance_id + 1) * GLOBAL_STATE_SIZE));
    ACLSHMEM_CHECK_RET(init_manager->reserve_heap());
    ACLSHMEM_CHECK_RET(init_manager->transport_init());
    ACLSHMEM_CHECK_RET(init_manager->setup_heap());
    return ACLSHMEM_SUCCESS;
}

int aclshmem_instance::memory_manager_init() {
    memory_manager = new memory_heap(state.heap_base, state.heap_size);
    if (memory_manager == nullptr) {
        SHM_LOG_ERROR("SHMEM Instance " << instance_id << " failed to initialize shared memory heap");
        return ACLSHMEM_INNER_ERROR;
    }
    return ACLSHMEM_SUCCESS;
}

int aclshmem_instance::team_init() {
    /* Initialize TEAM SYNC */
    int ret = aclshmemi_instance_team_init(&state);
    return ret;
}

int aclshmem_instance::sync_init() {
    return ACLSHMEM_SUCCESS;
}

int aclshmem_instance::sync_finalize() {
    return ACLSHMEM_SUCCESS;
}

int aclshmem_instance::team_finalize() {
    int ret = aclshmemi_instance_team_finalize(&state);
    return ret;
}

int aclshmem_instance::memory_manager_finalize() {
    if (memory_manager != nullptr) {
        delete memory_manager;
    }
    return ACLSHMEM_SUCCESS;
}

int aclshmem_instance::instance_finalize() {
    if (init_manager != NULL) {
        // shmem basic finalize
        ACLSHMEM_CHECK_RET(init_manager->remove_heap());
        ACLSHMEM_CHECK_RET(init_manager->transport_finalize());
        ACLSHMEM_CHECK_RET(init_manager->release_heap());
        ACLSHMEM_CHECK_RET(init_manager->finalize_device_state());
        delete init_manager;
    }
    SHM_LOG_INFO("SHMEM Instance " << instance_id << " Finalized.");
    return ACLSHMEM_SUCCESS;
}

int aclshmem_instance::barrier_all() {
    ACLSHMEM_CHECK_RET((boot_handle.is_bootstraped != true), "boot_handle not bootstraped, Please check if the method call occurs before initialization or after finalization.", ACLSHMEM_BOOTSTRAP_ERROR);
    return boot_handle.barrier(&boot_handle);
}

int aclshmem_instance::update_device_state() {
    return init_manager->update_device_state((void *)&state, sizeof(aclshmem_device_host_state_t));
}