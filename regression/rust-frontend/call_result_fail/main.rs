fn second(_a: u8, b: u8) -> u8 {
    b
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    assert!(second(x, y) == x);
}
