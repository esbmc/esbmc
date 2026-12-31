// `Box<dyn Error>`: `source` is the trait's default for one type, overridden
// for the other. The `Display` and `Debug` supertraits are not called.
use std::{error::Error, fmt};

#[derive(Debug)]
struct Low;
#[derive(Debug)]
struct High(Low);

impl fmt::Display for Low {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("low")
    }
}
impl fmt::Display for High {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("high")
    }
}
impl Error for Low {}
impl Error for High {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.0)
    }
}

fn check(x: u8) -> Result<u8, Box<dyn Error>> {
    match x {
        0 => Err(Box::new(Low)),
        1 => Err(Box::new(High(Low))),
        _ => Ok(x),
    }
}

fn main() {
    let x = esbmc::any_u8();
    match check(x) {
        Ok(v) => assert!(v == x && v > 1),
        Err(e) => assert!(e.source().is_none(), "has a source"),
    }
}
