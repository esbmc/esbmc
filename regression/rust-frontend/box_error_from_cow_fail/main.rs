use std::{borrow::Cow, error::Error};

fn check(n: u8) -> Result<u8, Box<dyn Error>> {
    if n == 200 {
        Err(Cow::Borrowed("text"))?;
    }
    Ok(n)
}

fn main() {
    assert!(check(esbmc::any_u8()).is_ok());
}
