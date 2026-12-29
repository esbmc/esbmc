fn main() {
    let mut x = 0u8;
    let mut y = 0u8;
    let mut r = &mut x;
    let mut i = 0u8;
    while i < 10 {
        *r += 1;
        r = if esbmc::any_bool() { &mut x } else { &mut y };
        i += 1;
    }
    *r += 1;
    assert!(x + y <= 10);
}
