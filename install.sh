#!/usr/bin/env bash
# Builds mpv-vsr and installs it for the current user.
set -euo pipefail

WHEEL=nvidia_vfx-0.2.0.0-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
WHEEL_URL=https://pypi.nvidia.com/nvidia-vfx/$WHEEL
WHEEL_SHA256=0252866a7b798a6f92c8543443d88f716e8c5bbc6a7ddd77a2754728dada9fa8
LIBS=(
    nvidia_vfx.libs/libcudart-256e6409.so.12.9.79
    nvvfx/libs/{libnppc,libnppial,libnppicc,libnppidei,libnppig}.so.12
    nvvfx/libs/libcudnn.so.9
    nvvfx/libs/{libNVCVImage,libnvngxruntime,libVideoFXLocal,libVideoFX,libnvVFXVideoSuperRes}.so
    nvvfx/libs/libnvidia-ngx-vsr.so.1.8.3
    nvvfx/libs/{libnvVFXTrueHDR.so,libnvidia-ngx-truehdr.so.1.2.3}
)

DATA=${XDG_DATA_HOME:-$HOME/.local/share}/mpv-vsr
MPV=${MPV_HOME:-${XDG_CONFIG_HOME:-$HOME/.config}/mpv}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() {
    cat <<EOF
usage: ./install.sh [--wheel FILE] [--uninstall]

  --wheel FILE   use an already downloaded $WHEEL
  --uninstall    remove everything except your settings (script-opts/vsr.conf)

Plugin and NVIDIA libraries go to $DATA,
the mpv script goes to $MPV/scripts.
EOF
}

die() { echo "error: $*" >&2; exit 1; }

wheel=
while (($#)); do
    case $1 in
        --wheel) (($# > 1)) || die "--wheel needs a file"; wheel=$(realpath "$2"); shift ;;
        --uninstall)
            rm -f "$MPV/scripts/vsr.lua" "$DATA"/{libmpv-vsr.so,vsr.vpy}
            for lib in "${LIBS[@]}"; do rm -f "$DATA/lib/$(basename "$lib")"; done
            rmdir "$DATA/lib" "$DATA" 2>/dev/null || true
            echo "mpv-vsr removed."
            exit ;;
        -h|--help) usage; exit ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done

[[ $(uname -sm) == "Linux x86_64" ]] || die "only x86_64 Linux is supported"
for cmd in make cc pkg-config curl unzip sha256sum mpv; do
    command -v "$cmd" >/dev/null || die "'$cmd' is required"
done
pkg-config --exists vapoursynth || die "VapourSynth (with headers) is required"
filters=$(mpv --no-config --vf=help)
[[ $filters == *" vapoursynth "* ]] ||
    die "this mpv was built without VapourSynth support"

make -C "$HERE"

missing=0
for lib in "${LIBS[@]}"; do
    [[ -s $DATA/lib/$(basename "$lib") ]] || missing=1
done
if ((missing)); then
    tmp=$(mktemp -d "${TMPDIR:-/var/tmp}/mpv-vsr.XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    if [[ -z $wheel ]]; then
        echo "Downloading the NVIDIA VFX SDK libraries (423 MB) from pypi.nvidia.com."
        echo "They are proprietary; by using them you accept the NVIDIA Software License Agreement."
        wheel=$tmp/$WHEEL
        curl -fL --progress-bar -o "$wheel" "$WHEEL_URL"
    fi
    echo "$WHEEL_SHA256  $wheel" | sha256sum --check --quiet || die "checksum mismatch: $wheel"
    unzip -q -j "$wheel" "${LIBS[@]}" -d "$tmp/lib"
    mkdir -p "$DATA/lib"
    mv "$tmp"/lib/* "$DATA/lib/"
fi

# Replace rather than overwrite: a running mpv may have the old plugin mapped.
install -Dm755 "$HERE/build/libmpv-vsr.so" "$DATA/libmpv-vsr.so.new"
mv "$DATA/libmpv-vsr.so.new" "$DATA/libmpv-vsr.so"
install -Dm644 "$HERE/mpv/vsr.vpy" "$DATA/vsr.vpy"
install -Dm644 "$HERE/mpv/vsr.lua" "$MPV/scripts/vsr.lua"
[[ -e $MPV/script-opts/vsr.conf ]] || install -Dm644 "$HERE/mpv/vsr.conf" "$MPV/script-opts/vsr.conf"

echo "Installed. Play a video and press Ctrl+u to toggle RTX VSR."
