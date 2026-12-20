fn main() {
    let x = esbmc::any_u8();
    let one = |v: u8| v.wrapping_add(1);
    let two = |v: u8| v.wrapping_add(2);
    let f: &dyn Fn(u8) -> u8 = &one;
    let g: &dyn Fn(u8) -> u8 = &two;
    assert!(f(x) != x.wrapping_add(1) || g(x) != x.wrapping_add(2));
}
