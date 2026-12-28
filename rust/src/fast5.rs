//! fast5 signal loading (fast5.cpp) through libhdf5: linked into Linux release builds (build.rs), otherwise opened at run time.
//! hid_t is a 32-bit int before HDF5 1.10 and 64-bit after, so the bindings exist for both widths.

use crate::common::throw;
use libloading::Library;
use std::ffi::{c_char, c_uint, c_void, CString};
use std::sync::OnceLock;

const LIB_NAMES: [&str; 14] = [
    "libhdf5.so",
    "libhdf5.so.310",
    "libhdf5.so.300",
    "libhdf5.so.200",
    "libhdf5.so.103",
    "libhdf5.so.101",
    "libhdf5_serial.so",
    "libhdf5_serial.so.103",
    "libhdf5_serial.so.100",
    "libhdf5.so.9",
    "libhdf5.dylib",
    "/opt/homebrew/lib/libhdf5.dylib",
    "/opt/homebrew/lib/libhdf5.320.dylib",
    "/opt/homebrew/lib/libhdf5.310.dylib",
];

/// HDF5 keeps global state and is usually built without thread safety, so every call takes this lock.
static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Hdf5 {
    lib: Library,
    wide: bool,
}

fn hdf5() -> &'static Hdf5 {
    static H: OnceLock<Hdf5> = OnceLock::new();
    H.get_or_init(|| {
        // RTLD_GLOBAL: HDF5 filter plugins such as VBZ resolve the H5 symbols from the global namespace
        let open = |n: &&str| unsafe { libloading::os::unix::Library::open(Some(*n), libc::RTLD_NOW | libc::RTLD_GLOBAL) }.ok().map(Library::from);
        // a build that links HDF5 statically (build.rs) carries it in the executable
        let this = libloading::os::unix::Library::this();
        let linked = unsafe { this.get::<unsafe extern "C" fn() -> i32>(b"H5open\0") }.is_ok();
        let lib = if linked { Some(Library::from(this)) } else { LIB_NAMES.iter().find_map(open) };
        let lib = lib.unwrap_or_else(|| {
            crate::common::fail("fast5 input needs the HDF5 shared library (libhdf5), which was not found on the library path.")
        });
        let (mut maj, mut min, mut rel) = (0 as c_uint, 0 as c_uint, 0 as c_uint);
        unsafe {
            let open = *lib.get::<unsafe extern "C" fn() -> i32>(b"H5open\0").unwrap();
            open();
            let v = *lib.get::<unsafe extern "C" fn(*mut c_uint, *mut c_uint, *mut c_uint) -> i32>(b"H5get_libversion\0").unwrap();
            v(&mut maj, &mut min, &mut rel);
        }
        Hdf5 { lib, wide: (maj, min) >= (1, 10) }
    })
}

macro_rules! bindings {
    ($m:ident, $hid:ty) => {
        mod $m {
            use super::*;
            type Hid = $hid;
            const DEFAULT: Hid = 0;

            struct F {
                fopen: unsafe extern "C" fn(*const c_char, c_uint, Hid) -> Hid,
                fclose: unsafe extern "C" fn(Hid) -> i32,
                dopen: unsafe extern "C" fn(Hid, *const c_char, Hid) -> Hid,
                dclose: unsafe extern "C" fn(Hid) -> i32,
                dread: unsafe extern "C" fn(Hid, Hid, Hid, Hid, Hid, *mut c_void) -> i32,
                dget_space: unsafe extern "C" fn(Hid) -> Hid,
                dget_create_plist: unsafe extern "C" fn(Hid) -> Hid,
                pget_filter: unsafe extern "C" fn(Hid, c_uint, *mut c_uint, *mut usize, *mut c_uint, usize, *mut c_char, *mut c_uint) -> i32,
                pclose: unsafe extern "C" fn(Hid) -> i32,
                sndims: unsafe extern "C" fn(Hid) -> i32,
                sdims: unsafe extern "C" fn(Hid, *mut u64, *mut u64) -> i32,
                sclose: unsafe extern "C" fn(Hid) -> i32,
                gopen: unsafe extern "C" fn(Hid, *const c_char, Hid) -> Hid,
                gclose: unsafe extern "C" fn(Hid) -> i32,
                ginfo: unsafe extern "C" fn(Hid, *const c_char, *mut u8, Hid) -> i32,
                lname: unsafe extern "C" fn(Hid, *const c_char, i32, i32, u64, *mut c_char, usize, Hid) -> isize,
                aopen: unsafe extern "C" fn(Hid, *const c_char, Hid) -> Hid,
                aread: unsafe extern "C" fn(Hid, Hid, *mut c_void) -> i32,
                aclose: unsafe extern "C" fn(Hid) -> i32,
                native_float: Hid,
            }

            fn f(lib: &Library) -> &'static F {
                static CACHE: OnceLock<F> = OnceLock::new();
                CACHE.get_or_init(|| {
                    // the symbol types come from the field types
                    unsafe fn s<T: Copy>(lib: &Library, name: &str) -> T {
                        *lib.get::<T>(format!("{name}\0").as_bytes()).unwrap_or_else(|_| crate::common::fail(format!("libhdf5 lacks {name}")))
                    }
                    unsafe {
                        F {
                            fopen: s(lib, "H5Fopen"),
                            fclose: s(lib, "H5Fclose"),
                            dopen: s(lib, "H5Dopen2"),
                            dclose: s(lib, "H5Dclose"),
                            dread: s(lib, "H5Dread"),
                            dget_space: s(lib, "H5Dget_space"),
                            dget_create_plist: s(lib, "H5Dget_create_plist"),
                            pget_filter: s(lib, "H5Pget_filter2"),
                            pclose: s(lib, "H5Pclose"),
                            sndims: s(lib, "H5Sget_simple_extent_ndims"),
                            sdims: s(lib, "H5Sget_simple_extent_dims"),
                            sclose: s(lib, "H5Sclose"),
                            gopen: s(lib, "H5Gopen2"),
                            gclose: s(lib, "H5Gclose"),
                            ginfo: s(lib, "H5Gget_info_by_name"),
                            lname: s(lib, "H5Lget_name_by_idx"),
                            aopen: s(lib, "H5Aopen"),
                            aread: s(lib, "H5Aread"),
                            aclose: s(lib, "H5Aclose"),
                            native_float: *s::<*const Hid>(lib, "H5T_NATIVE_FLOAT_g"),
                        }
                    }
                })
            }

            fn float_attr(f: &F, group: Hid, name: &str) -> f32 {
                let mut val = f32::NAN;
                if group < 0 {
                    return val;
                }
                let n = CString::new(name).unwrap();
                unsafe {
                    let a = (f.aopen)(group, n.as_ptr(), DEFAULT);
                    if a < 0 {
                        return val;
                    }
                    (f.aread)(a, f.native_float, &mut val as *mut f32 as *mut c_void);
                    (f.aclose)(a);
                }
                val
            }

            pub fn signal(lib: &Library, filename: &str, read_id: &str) -> Vec<f64> {
                let f = f(lib);
                let c = |s: String| CString::new(s).unwrap();
                unsafe {
                    let file = (f.fopen)(c(filename.to_string()).as_ptr(), 0, DEFAULT);
                    if file < 0 {
                        throw("IOerror", format!("Could not open file: {filename}"));
                    }
                    let signal_path = c(format!("/read_{read_id}/Raw/Signal"));
                    let dcheck = (f.dopen)(file, signal_path.as_ptr(), DEFAULT);
                    let dcpl = (f.dget_create_plist)(dcheck);
                    let (mut flags, mut nelmts, mut values) = (0 as c_uint, 1usize, [99 as c_uint; 1]);
                    let mut fname = [0 as c_char; 80];
                    let filter_id =
                        (f.pget_filter)(dcpl, 0, &mut flags, &mut nelmts, values.as_mut_ptr(), 79, fname.as_mut_ptr(), std::ptr::null_mut());
                    (f.pclose)(dcpl);
                    (f.dclose)(dcheck);
                    let vbz = filter_id == 32020;

                    let group = (f.gopen)(file, c(format!("/read_{read_id}/channel_id")).as_ptr(), DEFAULT);
                    let digitisation = float_attr(&f, group, "digitisation");
                    let offset = float_attr(&f, group, "offset");
                    let range = float_attr(&f, group, "range");
                    (f.gclose)(group);

                    let dset = (f.dopen)(file, signal_path.as_ptr(), DEFAULT);
                    if dset < 0 {
                        throw("BadFast5Field", "fast5 field could not be opened.");
                    }
                    let space = (f.dget_space)(dset);
                    if space < 0 {
                        (f.dclose)(dset);
                        (f.fclose)(file);
                        throw("BadFast5Field", "fast5 field could not be opened.");
                    }
                    let ndims = (f.sndims)(space);
                    if ndims != 1 {
                        (f.sclose)(space);
                        (f.dclose)(dset);
                        (f.fclose)(file);
                        throw("BadFast5Field", format!("expected 1D fast5 signal dataset, got {ndims}D."));
                    }
                    let mut n = 0u64;
                    (f.sdims)(space, &mut n, std::ptr::null_mut());
                    (f.sclose)(space);
                    let mut raw = vec![0f32; n as usize];
                    if (f.dread)(dset, f.native_float, 0, 0, DEFAULT, raw.as_mut_ptr() as *mut c_void) < 0 {
                        (f.dclose)(dset);
                        if vbz {
                            throw("VBZError", format!("This fast5 file is compressed with vbz: {filename}\nSee documentation (https://dnascent.readthedocs.io/en/latest/installation.html#building-from-source) for how to load vbz plugin."));
                        }
                        throw("BadFast5Field", "fast5 field could not be opened.");
                    }
                    (f.dclose)(dset);
                    (f.fclose)(file);
                    let unit = range / digitisation;
                    raw.iter().map(|&x| ((x + offset) * unit) as f64).collect()
                }
            }

            pub fn read_ids(lib: &Library, path: &str) -> Vec<String> {
                let f = f(lib);
                let root = CString::new("/").unwrap();
                unsafe {
                    let file = (f.fopen)(CString::new(path).unwrap().as_ptr(), 0, DEFAULT);
                    if file < 0 {
                        throw("IOerror", format!("Could not open file: {path}"));
                    }
                    // H5G_info_t: storage_type (int), then nlinks (hsize_t) at offset 8
                    let mut info = [0u8; 64];
                    if (f.ginfo)(file, root.as_ptr(), info.as_mut_ptr(), DEFAULT) < 0 {
                        eprintln!("error getting group info");
                        std::process::exit(1);
                    }
                    let nlinks = u64::from_ne_bytes(info[8..16].try_into().unwrap());
                    let mut out = Vec::with_capacity(nlinks as usize);
                    for i in 0..nlinks {
                        let size = (f.lname)(file, root.as_ptr(), 0, 0, i, std::ptr::null_mut(), 0, DEFAULT);
                        if size < 0 {
                            eprintln!("error getting group name size");
                            std::process::exit(1);
                        }
                        let mut buf = vec![0u8; size as usize + 1];
                        (f.lname)(file, root.as_ptr(), 0, 0, i, buf.as_mut_ptr() as *mut c_char, buf.len(), DEFAULT);
                        buf.truncate(size as usize);
                        let name = String::from_utf8_lossy(&buf).into_owned();
                        out.push(name.strip_prefix("read_").map(str::to_string).unwrap_or(name));
                    }
                    (f.fclose)(file);
                    out
                }
            }
        }
    };
}

bindings!(narrow, i32);
bindings!(wide, i64);

/// fast5_getSignal: fills r.raw in pA. Unlike pod5, the C++ applies no Dorado trimming here.
pub fn get_signal(r: &mut crate::reads::Read) {
    let h = hdf5();
    let raw = {
        let _g = LOCK.lock().unwrap();
        if h.wide {
            wide::signal(&h.lib, &r.filename, &r.read_id_fetch)
        } else {
            narrow::signal(&h.lib, &r.filename, &r.read_id_fetch)
        }
    };
    r.raw = raw;
    if r.raw.is_empty() {
        eprintln!("Empty signal found in fast5 file.");
        eprintln!("   ReadID: {}", r.read_id);
        eprintln!("   Filename: {}", r.filename);
        std::process::exit(1);
    }
}

pub fn read_ids(path: &str) -> Vec<String> {
    let h = hdf5();
    let _g = LOCK.lock().unwrap();
    if h.wide {
        wide::read_ids(&h.lib, path)
    } else {
        narrow::read_ids(&h.lib, path)
    }
}
