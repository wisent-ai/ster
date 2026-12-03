#!/usr/bin/env bash
# The release build Stado runs from .wisent-release.json. It receives the
# source, output, version and platform through the WISENT_* variables the
# installer sets, builds the one binary, and leaves under $WISENT_OUTPUT_DIR
# exactly the members the manifest's stage map names: release/ster, the
# archive a person downloads, and its checksum.
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
# Stado hands a release build the kompilator it compiles with as KOMPILATOR.
kompilator=${KOMPILATOR:?KOMPILATOR is required: Stado names the kompilator a release build compiles with}
source_dir=${WISENT_SOURCE_DIR:?WISENT_SOURCE_DIR is required}
output_dir=${WISENT_OUTPUT_DIR:?WISENT_OUTPUT_DIR is required}
platform=${WISENT_PLATFORM:?WISENT_PLATFORM is required}
version=${WISENT_VERSION:?WISENT_VERSION is required}

# The GPU each platform's release computes on besides the CPU: Apple's Metal
# on darwin-arm64 and darwin-amd64, where every Mac has it. linux-amd64 and
# linux-arm64 build for the CPU only, so they start on any Linux host; the two
# linux-amd64-cuda platforms add NVIDIA's CUDA, which links the CUDA runtime
# and so starts only where it is installed, each for the one compute
# capability its name says.
case "$platform" in
  darwin-arm64|darwin-amd64) features=(--features metal) ;;
  linux-amd64|linux-arm64) features=() ;;
  linux-amd64-cuda-hopper) features=(--features cuda); compute_cap=90 ;; # Hopper is compute capability 9.0: https://developer.nvidia.com/cuda-gpus
  linux-amd64-cuda-blackwell) features=(--features cuda); compute_cap=120 ;; # Blackwell RTX is 12.0: https://developer.nvidia.com/cuda-gpus
  *) printf 'unsupported release platform: %s\n' "$platform" >&2; exit 64 ;; # EX_USAGE: https://man.freebsd.org/cgi/man.cgi?query=sysexits&sektion=3
esac
# fallback: compute_cap is set only by the two CUDA platforms above; unset
# means the platform builds no CUDA kernels.
if [[ -n "${compute_cap:-}" ]]; then
  # 65 is sysexits.h's EX_DATAERR, the status this script's other builder
  # refusals (a builder of another platform, a version mismatch) exit with:
  # https://man.freebsd.org/cgi/man.cgi?query=sysexits
  # nvcc accepts only the host C++ compilers its release supports (NVIDIA's
  # installation guide lists them per CUDA release:
  # https://docs.nvidia.com/cuda/cuda-installation-guide-linux/#host-compiler-support-policy),
  # so the builder names the one Candle's kernel build is handed (cudaforge
  # reads NVCC_CCBIN); Ster chooses none for it.
  # fallback: an unset NVCC_CCBIN is refused here, by name.
  [[ -n "${NVCC_CCBIN:-}" ]] || {
    printf '%s needs NVCC_CCBIN, the host C++ compiler nvcc builds its kernels with: set it to one the CUDA release on this builder supports (https://docs.nvidia.com/cuda/cuda-installation-guide-linux/#host-compiler-support-policy)\n' "$platform" >&2
    exit 65  # sysexits.h EX_DATAERR: https://man.freebsd.org/cgi/man.cgi?query=sysexits
  }
  command -v nvcc >/dev/null || { printf '%s needs nvcc, the CUDA compiler, on PATH\n' "$platform" >&2; exit 65; } # EX_DATAERR: https://man.freebsd.org/cgi/man.cgi?query=sysexits&sektion=3
  # Compute capability 9.0 is Hopper (H100, H200, GH200) and 12.0 the
  # Blackwell RTX parts (GeForce RTX 50 series, RTX PRO Blackwell); the
  # Blackwell data-centre parts are 10.0 (B200, GB200) and 10.3 (B300,
  # GB300), and GB10 (DGX Spark) is 12.1:
  # https://developer.nvidia.com/cuda/gpus
  # Candle's kernel build (cudaforge) takes one CUDA_COMPUTE_CAP and compiles
  # every kernel for its arch-specific target, compute_90a or compute_120a,
  # one PTX text per kernel module (nvcc refuses --ptx for several
  # architectures), so one binary cannot carry both. Arch-specific PTX is
  # "not forward or backward compatible": each build runs on its own
  # capability only.
  # https://docs.nvidia.com/cuda/blackwell-compatibility-guide/#application-compatibility-on-blackwell-architecture
  # https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-feature-list
  # The platform names the capability; a CUDA_COMPUTE_CAP in the builder's
  # environment is replaced by it.
  nvcc --list-gpu-arch | grep -x "compute_$compute_cap" >/dev/null || {
    printf '%s compiles its kernels for compute_%s, which nvcc %s does not list: install a CUDA toolkit whose nvcc --list-gpu-arch lists it\n' \
      "$platform" "$compute_cap" "$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')" >&2
    exit 65  # sysexits.h EX_DATAERR: https://man.freebsd.org/cgi/man.cgi?query=sysexits
  }
  export CUDA_COMPUTE_CAP=$compute_cap
  # The named host compiler is checked before the build: nvcc preprocessing
  # an empty unit with it says whether this CUDA release accepts it.
  if ! refused=$(nvcc -ccbin "$NVCC_CCBIN" -x cu -E /dev/null -o /dev/null 2>&1); then
    printf 'nvcc %s does not accept NVCC_CCBIN %s as its host compiler: name one the CUDA release supports (https://docs.nvidia.com/cuda/cuda-installation-guide-linux/#host-compiler-support-policy); nvcc said: %s\n' \
      "$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')" "$NVCC_CCBIN" "$refused" >&2
    exit 65  # sysexits.h EX_DATAERR: https://man.freebsd.org/cgi/man.cgi?query=sysexits
  fi
  export NVCC_CCBIN
  printf '%s: compute capability %s, host compiler %s\n' "$platform" "$CUDA_COMPUTE_CAP" "$NVCC_CCBIN" >&2
fi
# The Rust target of the platform being built, as Stado's release worker names
# it from its platform catalog: built natively when it is this host's own
# triple, else across with --target (darwin-amd64 on darwin-arm64, linux-arm64
# on linux-amd64), linked with the program WISENT_LINKER names.
target=${WISENT_TARGET:?WISENT_TARGET is required: run the build from a Stado release worker, which names the target of $platform}
across=()
if [[ "$target" != "$(rustc -vV | sed -n 's/^host: //p')" ]]; then
  ls "$(rustc --print target-libdir --target "$target")"/libstd-* >/dev/null 2>&1 || rustup target add "$target" >&2  # stderr: ls only asks whether the target's standard library is installed; its "no such file" is that answer, and rustup adds it
  across=(--target "$target")
  if [[ -n "${WISENT_LINKER:-}" ]]; then across+=(--linker "$WISENT_LINKER"); fi  # fallback: without WISENT_LINKER the build links with the toolchain's default linker for the target
fi
declared=$(jq -r '[.packages[] | select(.member and .source.path == ".")][0].version // empty' "$source_dir/pakiety.json")
if [[ "$declared" != "$version" ]]; then
  printf 'WISENT_VERSION %s does not match pakiety.json version %s\n' "$version" "$declared" >&2
  exit 65 # EX_DATAERR: https://man.freebsd.org/cgi/man.cgi?query=sysexits&sektion=3
fi

build_root="$output_dir/.build"
release_dir="$output_dir/release"
mkdir -p "$build_root" "$release_dir"
# kompilator reads the locked private Git package (the onboarding runtime
# the GitHub star request runs on) from the manifest's private-sources input,
# whose mount Stado names as WISENT_INPUT_PRIVATE_SOURCES_DIR:
# a worker holds no Git credential.
built=$("$kompilator" build --package-dir "$source_dir" --release ${across[@]+"${across[@]}"} --bin ster ${features[@]+"${features[@]}"} --out "$build_root/release")

# The bare binary is what a stado-release install copies out of the stage
# map; the archive beside it is what a person downloads.
install -m u=rwx,go=rx "$built" "$release_dir/ster"
stage="$release_dir/ster-$platform"
archive="$release_dir/ster-$platform.tar.gz"
rm -rf "$stage" "$archive" "$archive.sha256"
mkdir -p "$stage"
install -m u=rwx,go=rx "$built" "$stage/ster"
install -m u=rw,go=r "$source_dir/LICENSE" "$stage/LICENSE"
install -m u=rw,go=r "$source_dir/README.md" "$stage/README.md"
tar -C "$release_dir" -czf "$archive" "ster-$platform"
rm -rf "$stage"
(
  cd "$release_dir"
  shasum --algorithm 256 "$(basename "$archive")" >"$(basename "$archive").sha256" # SHA-256: https://csrc.nist.gov/pubs/fips/180-4/upd1/final
)
printf '%s\n' "$archive"
