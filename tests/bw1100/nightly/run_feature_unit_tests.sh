#!/usr/bin/env bash
# Nightly KDA / DSA / mHC unit-test entry.
#
# Runs upstream Megatron-LM's own unit tests against the pinned commit prepared
# by prepare_megatron_lm.sh, with the HCU HIP kernel patches applied for the
# features that need them.
#
# This deliberately does NOT reuse tests/unit_tests/run_ci_test.sh: that script
# renames ${MEGATRON_PATH}/tests to tests_bak so the submodule's test package
# cannot shadow this repo's, and the upstream tests/ directory is exactly what
# these cases collect from.
#
# env:
#   FEATURE          kda | dsa | mhc (required)
#   GPUS_PER_NODE    ranks to launch (default 8)
#   DAS_HCU_CI_LOG_DIR  torchrun log destination
#   DAS_FEATURE_TESTS   override the test selection (space-separated paths,
#                       relative to the Megatron-LM checkout)
#   plus everything prepare_megatron_lm.sh reads.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

feature="${FEATURE:-}"
case "${feature}" in
    kda | dsa | mhc) ;;
    *)
        echo "ERROR: FEATURE must be one of kda, dsa, mhc (got '${feature}')" >&2
        exit 1
        ;;
esac

# --- feature matrix -------------------------------------------------------
# required_checks: the strict gate, as `<label>:<python import statement>`.
# A failing check fails the job instead of letting pytest skip its way to a
# green run that exercised no kernel. The expected providers all come from
# docker/Dockerfile (das-install) or requirements/requirements.txt.
case "${feature}" in
    kda)
        patches="kda"
        required_checks=(
            "flash_train.torch.chunk_kda:from flash_train.torch import chunk_kda"
            "fla.modules.fused_norm_gate:from fla.modules.fused_norm_gate import rms_norm_gated"
            "fla.modules.convolution:from fla.modules.convolution import causal_conv1d"
            "fla.modules.l2norm:from fla.modules.l2norm import l2norm"
            "fla.ops.gated_delta_rule:from fla.ops.gated_delta_rule import chunk_gated_delta_rule"
        )
        tests=(
            tests/unit_tests/ssm/test_kda.py
            tests/unit_tests/ssm/test_kda_gate_precision.py
        )
        ;;
    dsa)
        patches="dsa"
        # The HIP DSA kernels ship inside flash_train.torch. flash_mla is still
        # required: the patch only redirects the ROCm branch and leaves
        # _ensure_flash_mla() / the core/utils.py probe in place for the
        # non-ROCm path.
        required_checks=(
            "flash_train.torch:import flash_train.torch"
            "flash_train.torch.DSA:from flash_train.torch import DSA"
            "flash_train.torch.sparse_attn_forward:from flash_train.torch import sparse_attn_forward"
            "flash_mla:from flash_mla import flash_mla_sparse_fwd"
            "tilelang:import tilelang"
        )
        tests=(
            tests/unit_tests/transformer/experimental_attention_variant/test_attention_variant_dsa.py
            tests/unit_tests/transformer/test_attention_variant_dsa_gqa.py
            tests/unit_tests/transformer/experimental_attention_variant/test_dsa_tilelang_shapes.py
            tests/unit_tests/transformer/experimental_attention_variant/test_dsa_tilelang_kernels.py
            tests/unit_tests/determinism/kernels/test_dsa_tilelang_shapes.py
            tests/unit_tests/transformer/test_dsa_min_memory_kernels.py
            tests/unit_tests/context_parallel/runtime/test_dsa_indexer_logging.py
            tests/unit_tests/transformer/experimental_attention_variant/test_dsa_native_parity.py
            tests/unit_tests/transformer/experimental_attention_variant/test_dsa_backend_tp_sp_parity.py
        )
        deselect=(
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsa_tilelang_shapes.py::test_absorbed_shapes_match_reference_on_cuda"
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsa_tilelang_kernels.py::test_tilelang_indexer_backward_matches_pytorch"
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsa_tilelang_kernels.py::test_fused_sparse_indexer_target_and_kl_match_reference"
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsa_tilelang_kernels.py::test_fused_sparse_mla_absorbed_accepts_thd_sentinels"
            "tests/unit_tests/determinism/kernels/test_dsa_tilelang_shapes.py::test_absorbed_shape_forward_replays"
        )
        ;;
    mhc)
        patches="mhc"
        required_checks=(
            "flash_train.torch:import flash_train.torch"
            "FusedSinkhorn:from flash_train.torch import FusedSinkhorn"
            "FusedHAggregate:from flash_train.torch import FusedHAggregate"
            "FusedHPostBDA:from flash_train.torch import FusedHPostBDA"
            "FusedProjRmsComputeH:from flash_train.torch import FusedProjRmsComputeH"
        )
        tests=(
            tests/unit_tests/fusions/test_fused_mhc_kernels.py
            tests/unit_tests/transformer/test_mhc_precision.py
            tests/unit_tests/transformer/test_mhc_projection_recompute.py
            tests/unit_tests/transformer/test_mhc_block_manager.py
            tests/unit_tests/models/test_hybrid_mhc.py
            tests/unit_tests/pipeline_parallel/test_pp_mhc_dsv4_shapes.py
            # Needs the TE GPT layer spec; transformer-engine is in the image.
            tests/unit_tests/pipeline_parallel/test_pp_mhc_compatibility.py
        )
        deselect=(
            "tests/unit_tests/pipeline_parallel/test_pp_mhc_compatibility.py::test_mhc_schedule_matches_pp1[cp_variable-eager]"
            "tests/unit_tests/pipeline_parallel/test_pp_mhc_compatibility.py::test_mhc_schedule_matches_pp1[cp_variable-recompute_mhc]"
            "tests/unit_tests/pipeline_parallel/test_pp_mhc_compatibility.py::test_mhc_schedule_matches_pp1[vpp_cp_variable-eager]"
            "tests/unit_tests/pipeline_parallel/test_pp_mhc_compatibility.py::test_mhc_schedule_matches_pp1[vpp_cp_variable-recompute_mhc]"
        )
        ;;
esac

if [[ -n "${DAS_FEATURE_TESTS:-}" ]]; then
    read -r -a tests <<<"${DAS_FEATURE_TESTS}"
fi

# `set -u` safety for the features that deselect nothing.
deselect=("${deselect[@]:-}")
deselect_args=()
for node_id in "${deselect[@]}"; do
    [[ -n "${node_id}" ]] && deselect_args+=(--deselect "${node_id}")
done
if [[ -n "${DAS_DESELECT:-}" ]]; then
    read -r -a extra_deselect <<<"${DAS_DESELECT}"
    for node_id in "${extra_deselect[@]}"; do
        deselect_args+=(--deselect "${node_id}")
    done
fi

# --- DTK / conda, as in run_ci_test.sh ------------------------------------
dtk_env="${DTK_ENV:-/opt/dtk/env.sh}"
if [[ -n "${dtk_env}" && -f "${dtk_env}" ]]; then
    # shellcheck disable=SC1090
    source "${dtk_env}"
fi

# --- checkout + patch -----------------------------------------------------
export DAS_HCU_PATCHES="${patches}"
# shellcheck disable=SC1091
source "${script_dir}/prepare_megatron_lm.sh"

# --- strict dependency gate ----------------------------------------------
# Deliberately after prepare: the patched tree is what has to import.
echo "=== strict gate: ${feature} ==="
missing=()
for check in "${required_checks[@]}"; do
    label="${check%%:*}"
    stmt="${check#*:}"
    if python3 -c "${stmt}" >/dev/null 2>&1; then
        echo "  ok      ${label}"
    else
        echo "  MISSING ${label}"
        missing+=("${label}")
    fi
done
if [[ ${#missing[@]} -gt 0 ]]; then
    echo "ERROR: ${feature} nightly requires these in the image: ${missing[*]}" >&2
    echo "       Without them the tests skip rather than fail, which would report a" >&2
    echo "       green nightly that exercised no ${feature} kernel at all." >&2
    echo "       Expected providers are installed by docker/Dockerfile (das-install)" >&2
    echo "       and requirements/requirements.txt." >&2
    exit 1
fi

# --- test deps ------------------------------------------------------------
python3 -c "import pytest_mock" >/dev/null 2>&1 ||
    pip install --quiet "pytest-mock==3.14.0" ||
    echo "WARN: pytest-mock install failed; some tests may error" >&2

# --- launch ---------------------------------------------------------------
log_dir="${DAS_HCU_CI_LOG_DIR:-ci-logs/${feature}-unit}"
mkdir -p "${log_dir}"
log_dir="$(realpath -- "${log_dir}")"

gpus="${GPUS_PER_NODE:-8}"
[[ "${gpus}" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: GPUS_PER_NODE must be a positive integer" >&2; exit 1; }

# Keep the memory knobs the das PR bucket uses; NCCL_MAX_NCHANNELS is also set
# by the upstream conftest.
export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-1}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export ONE_LOGGER_JOB_CATEGORY=test
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export TOKENIZERS_PARALLELISM=false
export UNIT_TEST_MODE=1

cd "${MEGATRON_LM_ROOT}"

echo "=== ${feature} unit tests ==="
echo "megatron=${MEGATRON_LM_ROOT} @ $(git -C "${MEGATRON_LM_ROOT}" rev-parse --short HEAD)"
echo "patches=${patches:-<none>}"
echo "ranks=${gpus}"
printf 'test: %s\n' "${tests[@]}"
if [[ ${#deselect_args[@]} -gt 0 ]]; then
    printf 'deselect: %s\n' "${deselect[@]}"
fi

# Marker filter, matching what upstream CI runs in its default (dev) phase:
#   not experimental  - the conftest registers an --experimental opt-in and CI
#                       runs that as a separate phase; no selected file uses it.
#   not flaky_in_dev  - upstream's own dev-environment skip. These are tests
#                       their CI already considers unreliable (for DSA, the
#                       image builds flash_mla with FLASH_MLA_DISABLE_SM90=1),
#                       so a nightly failure here would not be our regression.
#   not flaky         - the LTS equivalent.
# test_dsa_native_parity.py keeps 49 of its 56 tests under this filter.
marker_filter="${DAS_MARKER_FILTER:-not experimental and not flaky and not flaky_in_dev}"

python3 -m torch.distributed.run \
    --nproc_per_node "${gpus}" \
    --nnodes "${NUM_NODES:-1}" \
    --master_addr "${MASTER_ADDR:-localhost}" \
    --master_port "${MASTER_PORT:-6000}" \
    --node_rank "${NODE_RANK:-0}" \
    --log-dir "${log_dir}" \
    --tee "0:3" \
    --redirects "3" \
    -m pytest -v -rA \
    -m "${marker_filter}" \
    "${deselect_args[@]}" \
    "${tests[@]}"
