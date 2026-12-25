extern "C" fn handler(_: u32) {}

fn main() {
    let address = handler as *const () as usize;
    assert!(address != 0);
    let closure: fn(u8) -> u8 = |x| x;
    assert!(closure as usize != 0);
    assert!(!(closure as *const u8).is_null());
    assert!(closure as *const u8 != std::ptr::null());
    let copy = address;
    assert!(copy == address);
}
