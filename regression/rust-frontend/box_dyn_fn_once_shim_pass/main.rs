fn main() {
    let k = esbmc::any_u8();
    esbmc::assume(k < 100);
    let c = |v: u8| v + k;
    let f: Box<dyn FnOnce(u8) -> u8> = Box::new(c);
    assert!(f(5) == k + 5);
}
