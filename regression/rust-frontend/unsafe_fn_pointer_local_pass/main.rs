unsafe fn read(p: *const u8) -> u8 {
    *p
}

fn main() {
    let v = esbmc::any_u8();
    let f: unsafe fn(*const u8) -> u8 = read;
    let g: unsafe fn(u8, u8) -> u8 = u8::wrapping_add;
    assert!(unsafe { g(f(&raw const v), 1) } == v.wrapping_add(1));
}
