fn main() {
    let c = |v: u8| v + 1;
    let f: &dyn Fn(u8) -> u8 = &c;
    let g: &dyn Fn(u8) -> u8 = &f;
    assert!(g(1) == 2);
}
