use std::{error::Error, fmt};

#[derive(Debug)]
struct Low;

impl fmt::Display for Low {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("low")
    }
}
impl Error for Low {}

fn check(x: u8) -> Result<u8, Low> {
    if x == 0 { Err(Low) } else { Ok(x) }
}

fn convert(x: u8) -> Result<u8, Box<dyn Error>> {
    let y = check(x)?;
    Ok(y)
}

fn main() {
    let x = esbmc::any_u8();
    assert!(convert(x).is_ok() == (x != 0));
}
