// The `continue` leaves the scope of the first `x`.
fn main() {
    let mut p = std::ptr::null();
    let mut i = 0u8;
    while i < 2 {
        i += 1;
        let x = i;
        if i == 1 {
            p = &raw const x;
            continue;
        }
        assert!(unsafe { *p } == 1);
    }
}
