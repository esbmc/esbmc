// `is`, `downcast_ref` and `Box<dyn Error>::downcast` of a `dyn Error`.
use std::{error::Error, fmt};

#[derive(Debug)]
struct Code(u8);
#[derive(Debug)]
struct Other(u8);

impl fmt::Display for Code {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("code")
    }
}
impl fmt::Display for Other {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("other")
    }
}
impl Error for Code {}
impl Error for Other {}

fn run(x: u8) -> Result<u8, Box<dyn Error>> {
    match x {
        0..=9 => Err(Box::new(Code(x))),
        10..=19 => Err(Box::new(Other(x))),
        _ => Ok(x),
    }
}

fn main() {
    let x = esbmc::any_u8();
    if let Err(e) = run(x) {
        assert!(e.is::<Code>() == (x < 10));
        assert!(e.downcast_ref::<Other>().is_none_or(|o| o.0 == x && x >= 10));
        match e.downcast::<Code>() {
            Ok(code) => assert!(code.0 == x),
            Err(e) => assert!(e.is::<Other>()),
        }
    }
}
