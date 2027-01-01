static mut BYTES: *const [u8] = std::ptr::slice_from_raw_parts(std::ptr::null(), 0);
fn main() {
    assert!(unsafe { BYTES.len() } == 0);
}
