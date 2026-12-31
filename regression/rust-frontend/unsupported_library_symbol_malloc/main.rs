#[unsafe(no_mangle)]
extern "C" fn malloc(_: usize) -> *mut u8 {
    std::ptr::null_mut()
}

// Fails natively: alloc calls this `malloc`.
fn main() {
    let mut v: Vec<u8> = Vec::new();
    assert!(v.try_reserve_exact(123).is_ok());
}
