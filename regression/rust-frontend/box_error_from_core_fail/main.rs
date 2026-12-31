// `?` converts the errors of core's `try_from` and `parse`.
use std::{convert::TryFrom, error::Error, num::ParseIntError, num::TryFromIntError};

fn narrow(x: u16) -> Result<u8, Box<dyn Error>> {
    Ok(u8::try_from(x)?)
}
fn parse(text: &str) -> Result<u8, Box<dyn Error>> {
    let v: u8 = text.parse()?;
    Ok(v)
}

fn main() {
    let x = esbmc::any_u16();
    match narrow(x) {
        Ok(v) => assert!(v as u16 == x),
        Err(e) => assert!(x > 255 && e.is::<TryFromIntError>()),
    }
    assert!(parse("12").is_ok_and(|v| v == 12));
    let e = parse("300").unwrap_err();
    assert!(!e.is::<ParseIntError>(), "parse");
}
