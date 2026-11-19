#!/usr/bin/env bash
# SPDX-License-Identifier: MulanPSL-2.0
#
# 从本包的 capabilities/*.v1.toml + capabilities/lib/ 下的 srv 生成两类产物：
#   rbnx-build/codegen/proto_gen          gRPC 桩与消息类
#   rbnx-build/codegen/robonix_mcp_types  MCP 工具签名用的请求/响应 dataclass
# start.sh 要求这两份都在，缺了直接退出——不要拿没生成的桩去起服务。
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
PKG="${RBNX_PACKAGE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$PKG"

if [[ "${RBNX_BUILD_CLEAN:-0}" == "1" ]]; then
    rm -rf rbnx-build/codegen rbnx-build/proto-staging
fi
mkdir -p rbnx-build

# --- 快速路径 -------------------------------------------------------------
# rbnx 在决定重建时会**先删掉** rbnx-build/.rbnx-built 再调本脚本，所以不能拿它当
# 判断依据（实测：boot 前写好标记，进到这里仍然"没有构建标记"）。
# 改用自己的契约指纹：capabilities/** + package_manifest.yaml 的内容 sha256 与上次
# 生成 codegen 时的记录一致、且产物齐全 → 直接跳过（单包约 8 s）。
STAMP=rbnx-build/.codegen-contract.sha256
hash_contracts() {
    { find capabilities -type f -print0 2>/dev/null; printf '%s\0' package_manifest.yaml; } \
        | sort -z | xargs -0 sha256sum 2>/dev/null | sha256sum | cut -d' ' -f1
}
CUR_HASH=$(hash_contracts)
reason=""
if [[ -n "${RBNX_BUILD_CLEAN:-}" && "${RBNX_BUILD_CLEAN}" != "0" ]]; then
    reason="RBNX_BUILD_CLEAN=${RBNX_BUILD_CLEAN}"
elif [[ "${RBNX_BUILD_FORCE:-0}" == "1" ]]; then
    reason="RBNX_BUILD_FORCE=1"
elif [[ ! -f rbnx-build/codegen/proto_gen/robonix_contracts_pb2.py ]]; then
    reason="缺少 proto_gen 产物"
elif ! compgen -G "rbnx-build/codegen/robonix_mcp_types/*_mcp.py" > /dev/null; then
    reason="缺少 robonix_mcp_types 产物"
elif [[ ! -f "$STAMP" ]]; then
    reason="没有契约指纹记录（首次）"
elif [[ "$(cat "$STAMP" 2>/dev/null)" != "$CUR_HASH" ]]; then
    reason="契约变了（capabilities/** 或 package_manifest.yaml）"
fi
if [[ -z "$reason" ]]; then
    echo "[grasp_geometry/build] codegen 已是最新（契约未变），跳过（契约指纹 ${CUR_HASH:0:12}）"
    # 顺序很重要：rbnx 用「包内目录 mtime 是否比 .rbnx-built 新」判断是否重建，所以
    # 任何写操作都必须在 touch 标记**之前**完成，否则标记立刻又"过期"。
    rm -rf rbnx-build/codegen/**/__pycache__ rbnx-build/codegen/*/__pycache__ 2>/dev/null || true
    find rbnx-build/codegen -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
    touch rbnx-build/.rbnx-built
    exit 0
fi
echo "[grasp_geometry/build] 重新生成 codegen（原因：${reason}）"
rm -f "$STAMP"

rbnx codegen -p "$PKG" --mcp --out-dir "$PKG/rbnx-build/codegen"

printf '%s' "$CUR_HASH" > "$STAMP"
touch rbnx-build/.rbnx-built
echo "[grasp_geometry/build] codegen 完成"
