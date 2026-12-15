use std::convert::Infallible;

fn half(x: u8) -> Result<u8, Infallible> {
    Ok(x / 2)
}

fn quarter(x: u8) -> Result<u8, Infallible> {
    let h = half(x)?;
    Ok(half(h)?)
}

fn main() {
    let x = esbmc::any_u8();
    let Ok(q) = quarter(x);
    assert!(q < 64);
    assert!(q == x / 4);
}
