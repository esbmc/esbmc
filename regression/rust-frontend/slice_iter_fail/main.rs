fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut n = 0u8;
    let mut t = 0u32;
    for v in a.iter() {
        n += 1;
        t += *v as u32;
    }
    assert!(n == 3);
    assert!(t != 765, "every element is visited");
}
