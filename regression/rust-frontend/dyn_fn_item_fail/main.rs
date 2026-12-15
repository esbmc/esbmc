fn sub(a: u8, b: u8) -> u8 {
    a - b
}

fn main() {
    let x = esbmc::any_u8();
    let f: &dyn Fn(u8, u8) -> u8 = &sub;
    assert!(f(x, 4) == x.wrapping_sub(4));
}
