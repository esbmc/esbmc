fn add(a: u8, b: u8) -> u8 {
    a + b
}

fn sub(a: u8, b: u8) -> u8 {
    a - b
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x > 3 && x < 100);
    let y = add(x, 100);
    assert!(y >= 100);
    assert!(sub(x, 3) == x - 3);
    assert!(add(sub(y, x), x) == y);
}
