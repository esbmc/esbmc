#[unsafe(export_name = "\x01malloc")]
extern "C" fn refuse(_: usize) -> *mut u8 {
    std::ptr::null_mut()
}

// Fails natively: the symbol is `malloc`, as LLVM drops the first byte of the name.
fn main() {
    let mut v: Vec<u8> = Vec::new();
    assert!(v.try_reserve_exact(123).is_ok());
}
