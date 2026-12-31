// `downcast` gives the box back, with its auto traits, if the type is another.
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

fn run(x: u8) -> Result<u8, Box<dyn Error + Send + Sync>> {
    match x {
        0..=9 => Err(Box::new(Code(x))),
        10..=19 => Err(Box::new(Other(x))),
        _ => Ok(x),
    }
}

fn main() {
    let x = esbmc::any_u8();
    if let Err(e) = run(x) {
        let e = e.downcast::<fmt::Error>().unwrap_err();
        match e.downcast::<Code>() {
            Ok(code) => assert!(code.0 == x && x < 10),
            Err(e) => {
                assert!(e.is::<Other>() && x >= 10);
                assert!(e.downcast::<Other>().unwrap().0 == x);
            }
        }
    }
}
