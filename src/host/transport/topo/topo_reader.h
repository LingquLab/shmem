/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MF_HYBRID_TRANSPORT_TOPO_READER_H
#define MF_HYBRID_TRANSPORT_TOPO_READER_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include <iomanip>
#include <sstream>
#include "nlohmann/json.hpp"

enum ACLSHMEM_FIX_TOPO {
    ACLSHMEM_ALL = 0,
    ACLSHMEM_FULLMESH,
    ACLSHMEM_CLOS
};

extern int FIX_TOPO_TYPE;

extern int FULLMESH_NUM;
extern int CLOS_NUM;
extern int PORT_NUM;

namespace shm {
namespace transport {

constexpr std::size_t HCCP_EID_RAW_SIZE = 16;
constexpr std::size_t HCCP_EID_HEX_SIZE = HCCP_EID_RAW_SIZE * 2;

struct RankInfo {
    uint32_t device_id{0};
    uint32_t local_id{0};
};

struct RootInfo {
    std::string topo_file_path;
    std::vector<RankInfo> rank_list;
    // deviceId -> localId
    std::unordered_map<uint32_t, uint32_t> deviceLocalIdMap;
    uint32_t device_id_offset{0};
    // eid size, shared by all devices in one rootinfo
    uint32_t eidCount{0};
    uint32_t fullmesh_eidCount{0};
    uint32_t clos_eidCount{0};
    // localId -> port -> eidIndex
    std::unordered_map<uint32_t, std::unordered_map<std::string, uint32_t>> portEidMap;
    // localId -> eidIndex -> eid raw bytes from rootinfo addr
    std::unordered_map<uint32_t, std::map<uint32_t, std::array<uint8_t, HCCP_EID_RAW_SIZE>>> eidAddrMap;
};

struct TopoEdge {
    uint32_t local_a{0};
    std::vector<std::string> local_a_ports;
    uint32_t local_b{0};
    std::vector<std::string> local_b_ports;
};

struct TopoInfo {
    uint32_t fullmesh_size{0};
    uint32_t clos_size{0};
    std::vector<TopoEdge> edge_list;
};

inline std::string BytesToHex(const std::array<uint8_t, HCCP_EID_RAW_SIZE>& bytes) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (size_t i = 0; i < bytes.size(); ++i) {
        oss << std::setw(2) << static_cast<int>(bytes[i]);
        if (i + 1 < bytes.size()) {
            oss << ":";
        }
    }
    return oss.str();
}

inline void PrintRootInfo(const RootInfo& info) {
    std::cout << "========== RootInfo ==========" << std::endl;
    std::cout << "topo_file_path    : " << info.topo_file_path << std::endl;
    std::cout << "rank_list size    : " << info.rank_list.size() << std::endl;
    std::cout << "device_id_offset  : " << info.device_id_offset << std::endl;
    std::cout << "eidCount          : " << info.eidCount << std::endl;
    std::cout << "fullmesh_eidCount : " << info.fullmesh_eidCount << std::endl;
    std::cout << "clos_eidCount     : " << info.clos_eidCount << std::endl;

    // deviceId -> localId
    std::cout << "\n--- deviceLocalIdMap (deviceId -> localId) ---" << std::endl;
    std::cout << "size: " << info.deviceLocalIdMap.size() << std::endl;
    for (const auto& [deviceId, localId] : info.deviceLocalIdMap) {
        std::cout << "  deviceId=" << deviceId << " -> localId=" << localId << std::endl;
    }

    // localId -> port -> eidIndex
    std::cout << "\n--- portEidMap (localId -> port -> eidIndex) ---" << std::endl;
    std::cout << "size: " << info.portEidMap.size() << std::endl;
    for (const auto& [localId, portMap] : info.portEidMap) {
        std::cout << "  localId=" << localId
                  << "  (ports: " << portMap.size() << ")" << std::endl;
        for (const auto& [port, eidIndex] : portMap) {
            std::cout << "      port=" << port
                      << "  -> eidIndex=" << eidIndex << std::endl;
        }
    }

    // localId -> eidIndex -> eid raw bytes
    std::cout << "\n--- eidAddrMap (localId -> eidIndex -> eidBytes) ---" << std::endl;
    std::cout << "size: " << info.eidAddrMap.size() << std::endl;
    for (const auto& [localId, eidMap] : info.eidAddrMap) {
        std::cout << "  localId=" << localId
                  << "  (eid entries: " << eidMap.size() << ")" << std::endl;
        for (const auto& [eidIndex, bytes] : eidMap) {
            std::cout << "      eidIndex=" << eidIndex
                      << "  -> bytes=[" << BytesToHex(bytes) << "]" << std::endl;
        }
    }

    std::cout << "==============================" << std::endl;
}


inline std::string PortsToString(const std::vector<std::string>& ports) {
    if (ports.empty()) {
        return "[]";
    }
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < ports.size(); ++i) {
        oss << ports[i];
        if (i + 1 < ports.size()) {
            oss << ", ";
        }
    }
    oss << "]";
    return oss.str();
}

inline void PrintTopoEdge(const TopoEdge& edge) {
    std::cout << "  local_a = " << edge.local_a << std::endl;
    std::cout << "      ports: " << PortsToString(edge.local_a_ports) << std::endl;
    std::cout << "  local_b = " << edge.local_b << std::endl;
    std::cout << "      ports: " << PortsToString(edge.local_b_ports) << std::endl;
}

inline void PrintTopoInfo(const TopoInfo& info) {
    std::cout << "========== TopoInfo ==========" << std::endl;
    std::cout << "topo fullmesh_size :" << info.fullmesh_size << std::endl;
    std::cout << "topo clos_size :" << info.clos_size << std::endl;
    std::cout << "edge_list size: " << info.edge_list.size() << std::endl;
    for (size_t i = 0; i < info.edge_list.size(); ++i) {
        std::cout << "--- edge[" << i << "] ---" << std::endl;
        PrintTopoEdge(info.edge_list[i]);
    }
    std::cout << "==============================" << std::endl;
}

inline std::string EidRawToHex(const std::array<uint8_t, HCCP_EID_RAW_SIZE>& raw) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setfill('0');
    for (auto b : raw) {
        oss << std::setw(2) << static_cast<int>(b);
    }
    return oss.str();
}

inline void PrintLocalEid(uint32_t localEidIndex,
                          const std::array<uint8_t, HCCP_EID_RAW_SIZE>& localEidRaw) {
    std::cout << "localEidIndex = " << localEidIndex
              << ", localEidRaw = " << EidRawToHex(localEidRaw) << std::endl;
}

inline std::string EidRawToHex(const uint8_t (&raw)[16]) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setfill('0');
    for (size_t i = 0; i < 16; ++i) {
        oss << std::setw(2) << static_cast<int>(raw[i]);
    }
    return oss.str();
}

inline void PrintEidRaw(const uint8_t (&raw)[16]) {
    std::cout << "eidRaw = " << EidRawToHex(raw) << std::endl;
}

class TopoReader {
public:
    static constexpr const char* ROOTINFO_PATH = "/etc/hccl_rootinfo.json";
    static constexpr const char* NEW_ROOTINFO_PATH = "/home/tools/new_hccl_rootinfo_phy_id.json";

    static bool LoadJsonFile(const std::string& path, nlohmann::json& data);
    static bool ParseRootInfo(RootInfo& out);
    static bool ParseNewRootInfo(RootInfo& out);
    static bool ParseTopoInfo(const std::string& path, TopoInfo& out);
    static bool GetLocalEidRouteForPeer(
        const RootInfo& root, const TopoInfo& topo, 
        uint32_t myLocalId, uint32_t peerLocalId, 
        uint32_t& localEidIndex, std::array<uint8_t, HCCP_EID_RAW_SIZE>& localEidRaw);
    static bool GetLocalEidCrossPOD(
        const RootInfo& root, const TopoInfo& topo, uint32_t portId,
        uint32_t myLocalId, uint32_t peerLocalId, 
        uint32_t& localEidIndex, std::array<uint8_t, HCCP_EID_RAW_SIZE>& localEidRaw);
    static bool GetLocalId(const RootInfo& root, uint32_t deviceId, uint32_t& localId);
    static bool GetLocalIdWithDeviceIdOffset(const RootInfo& root, uint32_t deviceId, uint32_t& localId);
    static uint32_t GetDeviceIdOffset(const RootInfo& root);

    static bool GetEidCount(const RootInfo& root, uint32_t& count);

private:
    static bool ParseEidRaw(const nlohmann::json& jsonValue, std::array<uint8_t, HCCP_EID_RAW_SIZE>& raw);
    static bool ParseUint(const nlohmann::json& jsonValue, uint32_t& value);
};

} // namespace transport
} // namespace shm

#endif // MF_HYBRID_TRANSPORT_TOPO_READER_H
