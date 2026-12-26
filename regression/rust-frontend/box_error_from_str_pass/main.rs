// A `&str` becomes a `Box<dyn Error>` of a private type of alloc's, by `?` and by `into`.
use std::{error::Error, fmt};

#[derive(Debug)]
struct Low;

impl fmt::Display for Low {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("low")
    }
}
impl Error for Low {}

fn check(x: u8) -> Result<u8, Box<dyn Error>> {
    if x == 0 {
        Err("zero")?;
    }
    if x == 1 {
        return Err("one".into());
    }
    if x == 2 {
        Err(Low)?;
    }
    Ok(x)
}

fn main() {
    let x = esbmc::any_u8();
    match check(x) {
        Ok(v) => assert!(v == x && x > 2),
        Err(e) => {
            assert!(x <= 2 && e.source().is_none());
            assert!(e.is::<Low>() == (x == 2), "type");
        }
    }
}
