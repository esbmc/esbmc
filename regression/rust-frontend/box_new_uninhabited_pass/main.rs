use std::error::Error;

fn widen(x: u8) -> Result<u32, Box<dyn Error>> {
    let x = u32::try_from(x)?;
    Ok(x)
}

fn main() {
    let x = esbmc::any_u8();
    assert!(widen(x).unwrap() == x as u32);
}
