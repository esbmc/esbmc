// `From` and `into` for `Box<dyn Error + Send + Sync>`, then for `Box<dyn Error>`.
use std::{error::Error, fmt};

#[derive(Debug)]
struct Low(u16);

impl fmt::Display for Low {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("low")
    }
}
impl Error for Low {}

fn check(x: u16) -> Result<u16, Box<dyn Error + Send + Sync>> {
    if x < 10 {
        return Err(Low(x).into());
    }
    Ok(x)
}

fn main() {
    let x = esbmc::any_u16();
    if let Err(e) = check(x) {
        assert!(e.downcast_ref::<Low>().unwrap().0 == x);
    }
    let e = Box::<dyn Error>::from(Low(x));
    let low = e.downcast::<Low>().unwrap();
    assert!(low.0 != 500, "value");
}
