#!/usr/bin/env bash
# Prepare a standalone Megatron-LM checkout for the kda/dsa/mhc nightly cases.
#
# Why a separate checkout instead of 3rdparty/Megatron-LM: this repo pins the
# submodule at a core_v0.19.x commit that does not contain the KDA, DSA or mHC
# sources at all (megatron/core/ssm/gated_delta_net/kda.py,
# megatron/core/transformer/experimental_attention_variant/, and
# megatron/core/fusions/fused_mhc_kernels.py are absent there). These cases
# therefore pin their own, newer Megatron-LM commit, the same way the bridge
# cases check out Megatron-bridge-das.
#
# Source this script; it exports MEGATRON_LM_ROOT and PYTHONPATH.
#
# env:
#   DAS_MEGATRON_LM_REPO  Megatron-LM remote (default: upstream NVIDIA)
#   DAS_MEGATRON_LM_REF   commit to pin (a full SHA; a branch name also works
#                         but makes the nightly non-reproducible)
#   MEGATRON_LM_ROOT      checkout destination (default: $GITHUB_WORKSPACE/.megatron-lm-hcu)
#   DAS_HCU_PATCHES       space-separated feature patches to apply: "dsa", "mhc"
#                         (empty for KDA, which needs no vendor kernel patch)

set -euo pipefail

prepare_megatron_lm() {
    local script_dir repo_root ref repo root patch
    local -a patches

    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    repo_root="$(cd "${script_dir}/../../.." && pwd)"

    repo="${DAS_MEGATRON_LM_REPO:-https://github.com/NVIDIA/Megatron-LM.git}"
    ref="${DAS_MEGATRON_LM_REF:-}"
    [[ -n "${ref}" ]] || { echo "ERROR: DAS_MEGATRON_LM_REF is required" >&2; return 1; }
    # Reject anything git could read as an option or a refspec with a path.
    [[ "${ref}" =~ ^[A-Za-z0-9][A-Za-z0-9._/-]*$ ]] || {
        echo "ERROR: unsafe DAS_MEGATRON_LM_REF: ${ref}" >&2
        return 1
    }

    root="${MEGATRON_LM_ROOT:-${GITHUB_WORKSPACE:-${repo_root}}/.megatron-lm-hcu}"
    root="$(realpath -m -- "${root}")"
    [[ "${root}" != "/" ]] || { echo "ERROR: refusing to use / as MEGATRON_LM_ROOT" >&2; return 1; }

    # A persistent runner keeps this directory between runs. Reuse it only when
    # it is a healthy checkout; otherwise start over, so an interrupted fetch
    # cannot leave a half-populated tree that later looks patched.
    if [[ -d "${root}/.git" ]] && git -C "${root}" rev-parse --verify -q HEAD >/dev/null 2>&1; then
        echo "Reusing Megatron-LM checkout at ${root}"
    else
        echo "Creating Megatron-LM checkout at ${root}"
        rm -rf -- "${root}"
        git init -q "${root}"
        git -C "${root}" remote add origin "${repo}"
    fi
    git -C "${root}" remote set-url origin "${repo}"
    git config --global --get-all safe.directory 2>/dev/null |
        grep -Fqx -- "${root}" || git config --global --add safe.directory "${root}"

    # Same pattern as the bridge cases: a shallow fetch of an unadvertised
    # commit is refused by some servers, so fall back to the full history.
    if ! git -C "${root}" rev-parse --verify -q "${ref}^{commit}" >/dev/null 2>&1; then
        if ! git -C "${root}" fetch --depth 1 origin "${ref}"; then
            echo "Shallow fetch of ${ref} failed; retrying with full history"
            git -C "${root}" fetch origin
        fi
    fi
    # FETCH_HEAD after a --depth 1 fetch of a SHA, else the resolved ref.
    if git -C "${root}" rev-parse --verify -q "${ref}^{commit}" >/dev/null 2>&1; then
        git -C "${root}" checkout -q --detach "${ref}"
    else
        git -C "${root}" checkout -q --detach FETCH_HEAD
    fi
    # Drop any patch left by an earlier run before re-applying below.
    git -C "${root}" reset -q --hard HEAD
    git -C "${root}" clean -qfd
    echo "Megatron-LM at $(git -C "${root}" rev-parse HEAD)"

    read -r -a patches <<<"${DAS_HCU_PATCHES:-}"
    for patch in "${patches[@]}"; do
        [[ "${patch}" =~ ^[a-z_]+$ ]] || {
            echo "ERROR: unsafe patch name: ${patch}" >&2
            return 1
        }
        local patch_file="${script_dir}/megatron_hip_${patch}.patch"
        [[ -f "${patch_file}" ]] || {
            echo "ERROR: ${patch_file} not found" >&2
            return 1
        }
        # Idempotent, as in the bridge's patch_apply.sh: a tree that already
        # carries the patch reverse-applies cleanly and is treated as success.
        if git -C "${root}" apply --check "${patch_file}" 2>/dev/null; then
            git -C "${root}" apply "${patch_file}"
            echo "[Patch] applied: megatron_hip_${patch}.patch"
        elif git -C "${root}" apply --check -R "${patch_file}" 2>/dev/null; then
            echo "[Patch] already applied: megatron_hip_${patch}.patch"
        else
            echo "ERROR: cannot apply ${patch_file} at $(git -C "${root}" rev-parse --short HEAD)." >&2
            echo "       The pinned ref has drifted from the commit the patch was rebased onto;" >&2
            echo "       regenerate it against DAS_MEGATRON_LM_REF." >&2
            return 1
        fi
    done

    # Only the Megatron-LM checkout and the sitecustomize shim. This repo's own
    # root is deliberately absent: its tests/ package would shadow the upstream
    # tests/ package these cases collect from.
    export MEGATRON_LM_ROOT="${root}"
    export PYTHONPATH="${root}:${repo_root}/tests/bw1100/ci"
    echo "MEGATRON_LM_ROOT=${MEGATRON_LM_ROOT}"
}

prepare_megatron_lm
