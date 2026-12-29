extern "C" {
    fn get() -> *mut u32;
}

fn main() {
    let f: unsafe extern "C" fn() -> *mut u32 = get;
    unsafe { *f() = 1 };
}
