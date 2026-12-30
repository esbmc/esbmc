extern "C" {
    fn put(p: *mut u32);
}

fn main() {
    let mut x = 1u32;
    let f: unsafe extern "C" fn(*mut u32) = put;
    unsafe { f(&raw mut x) };
    assert!(x == 1);
}
