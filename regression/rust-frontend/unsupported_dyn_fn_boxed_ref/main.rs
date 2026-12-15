fn main() {
    let x = esbmc::any_bool();
    let c1 = |v: u8| v + 1;
    let c2 = |v: u8| v + 2;
    let f: &dyn Fn(u8) -> u8 = if x { &c1 } else { &c2 };
    let g: Box<dyn Fn(u8) -> u8 + '_> = Box::new(f);
    assert!(g(1) > 1);
}
