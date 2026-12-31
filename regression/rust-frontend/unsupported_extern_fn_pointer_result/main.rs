extern "C" {
    fn buffer() -> *mut u8;
}

fn main() {
    let p = unsafe { buffer() };
    assert!(!p.is_null());
}
