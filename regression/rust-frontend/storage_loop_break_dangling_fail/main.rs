fn main() {
    let mut p: *const u8 = std::ptr::null();
    let n = esbmc::any_u8();
    let mut i = 0u8;
    while i < 3 {
        i += 1;
        let x = i;
        if i == 1 {
            p = &raw const x;
        }
        if i == n {
            break;
        }
    }
    assert!(unsafe { *p } == 1);
}
