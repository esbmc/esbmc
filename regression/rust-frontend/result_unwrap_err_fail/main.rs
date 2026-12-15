fn parse(x: u8) -> Result<u8, (u8, bool)> {
    if x < 100 {
        Ok(x)
    } else {
        Err((x, x == 255))
    }
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x > 90);
    let (y, max) = parse(x).unwrap_err();
    assert!(y >= 100 && max == (y == 255));
}
