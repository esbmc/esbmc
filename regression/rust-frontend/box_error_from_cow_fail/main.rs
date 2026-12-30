use std::{borrow::Cow, error::Error};

fn check(n: u8) -> Result<u8, Box<dyn Error>> {
    if n == 200 {
        Err(Cow::Borrowed("text"))?;
    }
    Ok(n)
}

fn main() {
    let n = esbmc::any_u8();
    assert!(check(n).is_ok());
}
