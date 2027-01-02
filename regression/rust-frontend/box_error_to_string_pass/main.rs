use std::error::Error;
use std::fmt;

#[derive(Debug)]
struct Busy;
impl fmt::Display for Busy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("busy")
    }
}
impl Error for Busy {}

fn check(n: u8) -> Result<u8, Box<dyn Error>> {
    if n > 100 {
        return Err(Box::new(Busy));
    }
    Ok(u8::try_from(u16::from(n) + 256)?)
}
fn main() {
    let n = esbmc::any_u8();
    let text = check(n).unwrap_err().to_string();
    assert!((text == "busy") == (n > 100));
    assert!(text.len() == if n > 100 { 4 } else { 47 });
}
