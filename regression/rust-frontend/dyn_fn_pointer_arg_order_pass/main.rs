fn sub(a: u8, b: u8) -> u8 {
    a - b
}

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    esbmc::assume(x < y);
    let f: &dyn Fn(u8, u8) -> u8 = &(sub as fn(u8, u8) -> u8);
    assert!(f(y, x) == y - x);
}
