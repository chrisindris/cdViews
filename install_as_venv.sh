#! /bin/bash

# ensure that cuda 12.8 is being used; ln -sfn /usr/local/cuda-12.8 /etc/alternatives/cuda

# --- for reading cluster-specific settings ---
. $(find $(REGEX="(.*cdViews[^/]*).*" && [[ $PWD =~ $REGEX ]] && echo "${BASH_REMATCH[1]}") -name "env.sh")

export MAX_JOBS=1 # prevent OOM on login node

# usage() {
#     echo "Usage: $0 (RORQUAL|FIR|NIBI|NARVAL|TRILLIUM|KILLARNEY)"
#     exit 1
# }
#
# if [ $# -ne 1 ]; then
#     usage
# fi
#
# if [ $1 != "RORQUAL" ] && [ $1 != "FIR" ] && [ $1 != "NIBI" ] && [ $1 != "NARVAL" ] && [ $1 != "TRILLIUM" ] && [ $1 != "KILLARNEY" ]; then
#     usage
# fi
#
# # get the parent of the project directory
# if [[ "$PWD" == *cdViews-LFS* ]]; then
#     PROJECT_PARENT="${PWD%%cdViews-LFS*}"
#     PROJECT_DIR="$PROJECT_PARENT/cdViews-LFS"
#     sysconfigtool_DIR_PATH="$PROJECT_DIR/scripts"
# elif [[ "$PWD" == *cdViews* ]]; then
#     PROJECT_PARENT="${PWD%%cdViews*}"
#     PROJECT_DIR="$PROJECT_PARENT/cdViews"
#     sysconfigtool_DIR_PATH="$PROJECT_DIR/scripts"
# else
#     echo "Error: Could not find 'cdViews-LFS' or 'cdViews' in the current path."
#     exit 1
# fi
#
# export PYTHONPATH="$PYTHONPATH:$sysconfigtool_DIR_PATH"

lmod_preflight() {
	local lmod_init="/cvmfs/soft.computecanada.ca/custom/software/lmod/lmod/init/bash"
	local lmod_exec="/cvmfs/soft.computecanada.ca/custom/software/lmod/lmod/libexec/lmod"
	local resolved_init
	local resolved_exec

	if [[ ! -e "$lmod_init" || ! -e "$lmod_exec" ]]; then
		echo "ERROR: Lmod bootstrap path is unavailable on this node."
		echo "  lmod init: $lmod_init"
		echo "  lmod exec: $lmod_exec"
		ls -l "$lmod_init" "$lmod_exec" 2>/dev/null || true
		exit 1
	fi

	resolved_init=$(readlink -f "$lmod_init" 2>/dev/null || true)
	resolved_exec=$(readlink -f "$lmod_exec" 2>/dev/null || true)
	if [[ -z "$resolved_init" || -z "$resolved_exec" ]]; then
		echo "ERROR: Lmod symlink resolution failed before module initialization."
		echo "  lmod init: $lmod_init"
		echo "  lmod exec: $lmod_exec"
		ls -l "$lmod_init" "$lmod_exec" 2>/dev/null || true
		exit 1
	fi
}

# DeepSpeed 0.18 cpu_arch() always returns -march=x86-64-v3 on x86, while
# simd_width() sets -D__AVX512__ from CPU flags. AVX-512 intrinsics in
# cpu_adam then fail to inline (target specific option mismatch). CFLAGS /
# CXXFLAGS do not reach this JIT: DeepSpeed passes cpu_arch() as extra_cflags.
# Patch after pip install; the Alliance wheel does not prebuild CPUAdam.
patch_deepspeed_cpu_arch() {
	python - <<'PY'
from pathlib import Path
import site

old_line = "        return '-march=x86-64-v3'"
replacement = (
    "        flags = cpu_info.get('flags', '')\n"
    "        flags_str = ' '.join(flags) if isinstance(flags, (list, tuple, set)) else str(flags)\n"
    "        if 'avx512' in flags_str:\n"
    "            return '-march=x86-64-v4'\n"
    "        return '-march=x86-64-v3'"
)
marker = "return '-march=x86-64-v4'"

patched = False
for site_dir in site.getsitepackages():
    builder_path = Path(site_dir) / "deepspeed" / "ops" / "op_builder" / "builder.py"
    if not builder_path.is_file():
        continue
    builder_text = builder_path.read_text()
    if marker in builder_text:
        print(f"Already patched {builder_path}")
        patched = True
        break
    if old_line not in builder_text:
        raise SystemExit(f"ERROR: expected cpu_arch() return not found in {builder_path}")
    builder_path.write_text(builder_text.replace(old_line, replacement, 1))
    print(f"Patched {builder_path}")
    patched = True
    break
if not patched:
    raise SystemExit("ERROR: DeepSpeed builder.py not found in site-packages")
PY
}

prebuild_cpu_adam() {
	if [[ "${DS_BUILD_CPU_ADAM}" != "1" ]]; then
		echo "Skipping CPUAdam prebuild (DS_BUILD_CPU_ADAM=${DS_BUILD_CPU_ADAM})"
		return 0
	fi
	if [[ -z "${VENV_CDVIEWS}" ]]; then
		echo "ERROR: VENV_CDVIEWS is not set; cannot prebuild CPUAdam"
		exit 1
	fi

	export TORCH_EXTENSIONS_DIR="${VENV_CDVIEWS%/}/torch_extensions"
	mkdir -p "${TORCH_EXTENSIONS_DIR}"

	local root
	for root in \
		"${TORCH_EXTENSIONS_DIR}" \
		"${HOME}/.cache/torch_extensions" \
		"/tmp/torch_extensions" \
		"${SLURM_TMPDIR}/.cache/torch_extensions"; do
		if [[ -d "$root" ]]; then
			find "$root" -type d -name "cpu_adam" -prune -exec rm -rf {} +
		fi
	done

	echo "Prebuilding DeepSpeed CPUAdam into ${TORCH_EXTENSIONS_DIR}"
	python -c "import deepspeed; deepspeed.ops.op_builder.CPUAdamBuilder().load(); print('cpu_adam OK')"
}

# if SLURM_TMPDIR is not set, set it to /tmp
if [ -z "$SLURM_TMPDIR" ]; then
	SLURM_TMPDIR="/tmp"
fi

export HF_HUB_OFFLINE=1
export MPLCONFIGDIR="${SLURM_TMPDIR}/.config/matplotlib"
# export HF_HOME="$(python3 -c "import sysconfigtool; print(sysconfigtool.read('${1}', 'HF_HOME'))")"
# export HF_HUB_CACHE="$(python3 -c "import sysconfigtool; print(sysconfigtool.read('${1}', 'HF_HUB_CACHE'))")"
# export TRITON_CACHE_DIR="$(python3 -c "import sysconfigtool; print(sysconfigtool.read('${1}', 'TRITON_CACHE_DIR'))")"
# export FLASHINFER_WORKSPACE_BASE="$(python3 -c "import sysconfigtool; print(sysconfigtool.read('${1}', 'FLASHINFER_WORKSPACE_BASE'))")"
# if [ -z "$VENV_CDVIEWS" ]; then
#     export VENV_CDVIEWS="$(python3 -c "import sysconfigtool; print(sysconfigtool.read('${1}', 'VENV_CDVIEWS'))")"
# fi
echo "VENV_CDVIEWS: $VENV_CDVIEWS"
# export TORCH_CUDA_ARCH_LIST="9.0" # for clusters with a100 GPUs
# export TORCH_EXTENSIONS_DIR="${SLURM_TMPDIR}/.cache/torch_extensions" # needed for cpu_adam; set in env.sh
export PYTORCH_KERNEL_CACHE_PATH="${SLURM_TMPDIR}/.cache/torch/kernels"
export FORCE_TORCHRUN=1
export WANDB_MODE=offline
export WANDB_DIR="${PROJECT_DIR}/wandb/"
export DISABLE_VERSION_CHECK=1 # since the automatic detector doesn't automatically see that transformers==4.57.1+computecanada is the same as transformers==4.57.1

# --- build CPU Adam if we have set DS_BUILD_CPU_ADAM, BUILD_UTILS and DS_BUILD_OPS to 1 (as default, we build) ---

# needed when we get AttributeError: 'DeepSpeedCPUAdam' object has no attribute 'ds_opt_adam'
export DS_BUILD_CPU_ADAM=${DS_BUILD_CPU_ADAM:-1}
export BUILD_UTILS=${BUILD_UTILS:-1}
export DS_BUILD_OPS=${DS_BUILD_OPS:-1}

# Auto-detect AVX-512 support and set compiler flags for building CPU extensions.
# If `DS_FORCE_BUILD_CPU_ADAM=1` is set in the environment, force build regardless
# of detection. If AVX-512 is not present, disable building CPU Adam to avoid
# JIT compile failures on machines without AVX-512.
if [ -z "${DS_FORCE_BUILD_CPU_ADAM}" ]; then
	if command -v lscpu >/dev/null 2>&1; then
		if lscpu | grep -qi avx512; then
			echo "AVX-512 support detected — enabling AVX-512 compile flags for native extensions"
			gcc --version
			g++ --version
			export CFLAGS="-O3 -march=native -mavx512f -mavx512dq -mavx512bw"
			export CXXFLAGS="-O3 -std=c++17 -march=native -mavx512f -mavx512dq -mavx512bw"
		else
			echo "No AVX-512 support detected — disabling DS_BUILD_CPU_ADAM to avoid build errors"
			export DS_BUILD_CPU_ADAM=0
		fi
	else
		echo "lscpu not found — leaving DS_BUILD_CPU_ADAM=${DS_BUILD_CPU_ADAM} (set DS_FORCE_BUILD_CPU_ADAM=1 to override)"
	fi
else
	echo "DS_FORCE_BUILD_CPU_ADAM is set — forcing CPUAdam build (ensure your CPU and toolchain support AVX-512)"
fi

# --- decide on the cuda version to use ---
if [[ "$VENV_CDVIEWS" == *venv_cdviews_replication* ]]; then
	module load StdEnv gcc openmpi cuda/12.6 python/3.11 opencv arrow # 12.6 is more compatible than 12.9 for AllianceCan's torch versions.
	FLASH_ATTN="flash_attn-2.8.3.post2+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64"
	pwd
	echo "${FLASH_ATTN}.whl"

    mkdir -p wheelhouse
	pushd wheelhouse || { echo "pushd failed"; exit 1; }
	if [ ! -f "${FLASH_ATTN}.whl" ]; then
		FLASH_ATTN_VERSION_TMP="${FLASH_ATTN#*flash_attn-}"
		FLASH_ATTN_VERSION="${FLASH_ATTN_VERSION_TMP%%+cu*}"
		wget "https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VERSION}/${FLASH_ATTN}.whl"
	fi
	popd || { echo "popd failed"; exit 1; }

	virtualenv --no-download "$VENV_CDVIEWS"
	source "${VENV_CDVIEWS}/bin/activate"
	python -m pip install --no-cache-dir --upgrade pip packaging wheel setuptools
    # transformers >=5.2.0 for Qwen3.5; transformers==4.57.1 for Qwen2.5 and LLaVa-3D
    # for inspiration from LLaMA-Factory of other packages to incorporate: python3 -m pip install packaging psutil pandas pillow decorator scipy matplotlib platformdirs pyarrow sympy wandb ray h5py "transformers==4.57.1" flash_linear_attention causal_conv1d -e ".[torch,metrics,deepspeed,liger-kernel]"
	pip install -e ".[train]" easydict pytest h5py pillow "wheelhouse/${FLASH_ATTN}.whl"
	lmod_preflight
    patch_deepspeed_cpu_arch
	prebuild_cpu_adam
else
	echo "Error: The specified VENV_CDVIEWS at $VENV_CDVIEWS does not appear to be configured for a supported CUDA version. Please set VENV_CDVIEWS to a virtual environment that has been set up with supported CUDA support."
	exit 1
fi