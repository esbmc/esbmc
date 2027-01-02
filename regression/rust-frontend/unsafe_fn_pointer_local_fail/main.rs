unsafe fn read(p: *const u8) -> u8 {
    *p
}

fn main() {
    let f: unsafe fn(*const u8) -> u8 = read;
    assert!(unsafe { f(std::ptr::null()) } == 0);
}
