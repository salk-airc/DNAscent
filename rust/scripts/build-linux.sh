#!/bin/sh
# Cross-build the x86_64 Linux binary (glibc 2.31) using the rsbuild container as C compiler and linker.
# Needs: docker container "rsbuild" (see docker-gcc.sh) and target/linux-sysroot with its /usr/include.
set -e
cd "$(dirname "$0")/.."
S=$PWD/scripts
SR=$PWD/target/linux-sysroot
export BINDGEN_EXTRA_CLANG_ARGS_x86_64_unknown_linux_gnu="--sysroot=$SR -I$SR/usr/include/x86_64-linux-gnu -I$SR/usr/lib/gcc/x86_64-linux-gnu/9/include"
export CC_x86_64_unknown_linux_gnu=$S/docker-gcc.sh AR_x86_64_unknown_linux_gnu=$S/docker-ar.sh
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=$S/docker-gcc.sh
# HDF5 1.8.14 built in the C++ image, linked statically like the C++ (see build.rs)
mkdir -p $SR/hdf5
[ -f $SR/hdf5/libhdf5.a ] || docker cp rsbuild:/app/DNAscent/hdf5-1.8.14/hdf5/lib/libhdf5.a $SR/hdf5/libhdf5.a
export DNASCENT_HDF5_STATIC=$SR/hdf5
cargo build --release --target x86_64-unknown-linux-gnu "$@"
