fn add(a: u8, b: u8) -> u8 {
    a + b
}

fn main() {
    let x = esbmc::any_u8();
    let _ = add(x, 100);
}
