use std::{borrow::Cow, error::Error};

fn check(n: u8) -> Result<u8, Box<dyn Error>> {
    match n {
        0 => Err(Cow::Borrowed("zero"))?,
        1 => Err(Cow::Owned(String::from("one")))?,
        _ => Ok(n),
    }
}

fn main() {
    let n = esbmc::any_u8();
    match check(n) {
        Ok(v) => assert!(v == n && n > 1),
        Err(e) => assert!(n <= 1 && e.source().is_none()),
    }
    let e: Box<dyn Error + Send + Sync> = Cow::Borrowed("text").into();
    assert!(!e.is::<std::fmt::Error>());
}
