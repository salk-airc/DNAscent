// With DNASCENT_HDF5_STATIC=<dir holding libhdf5.a> (set by scripts/build-linux.sh) the HDF5 library is linked in whole and
// exported, as the C++ links HDF5 1.8.14 statically; fast5.rs then finds it in the executable instead of a system libhdf5.
fn main() {
    println!("cargo:rerun-if-env-changed=DNASCENT_HDF5_STATIC");
    if let Ok(dir) = std::env::var("DNASCENT_HDF5_STATIC") {
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=static:+whole-archive=hdf5");
        println!("cargo:rustc-link-lib=dylib=z");
        println!("cargo:rustc-link-arg-bins=-Wl,--export-dynamic");
    }
}
