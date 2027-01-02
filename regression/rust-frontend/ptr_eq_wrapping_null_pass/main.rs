fn main() {
    let x = 5u8;
    let p = &x as *const u8;
    // The address wraps to 0, though the pointer still belongs to `x`.
    assert!(p.wrapping_sub(p.addr()) == std::ptr::null());
}
