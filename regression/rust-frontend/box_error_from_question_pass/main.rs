// `?` converts two error types into `Box<dyn Error>`; each keeps its type and value.
use std::{error::Error, fmt};

#[derive(Debug)]
struct Low(u8);
#[derive(Debug)]
struct High(u32, u8);

impl fmt::Display for Low {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("low")
    }
}
impl Error for Low {}
impl fmt::Display for High {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("high")
    }
}
impl Error for High {}

fn low(x: u8) -> Result<u8, Low> {
    if x < 10 { Err(Low(x)) } else { Ok(x) }
}
fn high(x: u8) -> Result<u8, High> {
    if x > 200 { Err(High(x as u32 + 1000, x)) } else { Ok(x) }
}
fn check(x: u8) -> Result<u8, Box<dyn Error>> {
    let y = low(x)?;
    Ok(high(y)?)
}

fn main() {
    let x = esbmc::any_u8();
    match check(x) {
        Ok(v) => assert!(v == x && (10..=200).contains(&x)),
        Err(e) => {
            assert!(e.is::<Low>() == (x < 10));
            match e.downcast_ref::<High>() {
                Some(h) => assert!(h.0 == x as u32 + 1000 && h.1 == x, "high"),
                None => assert!(e.downcast_ref::<Low>().unwrap().0 == x),
            }
        }
    }
}
