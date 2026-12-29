// Only a zero-sized access may use a null pointer.
fn main() {
    let p: *const [u32; 1] = std::ptr::null();
    unsafe { p.read() };
}
