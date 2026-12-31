fn half(x: u8) -> Result<u8, u8> {
    if x % 2 == 0 {
        Ok(x / 2)
    } else {
        Err(x)
    }
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 10);
    let h = half(x).expect("odd input");
    assert!(h < 5);
}
