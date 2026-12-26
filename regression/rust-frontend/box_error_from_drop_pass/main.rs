// Dropping the box runs the destructor of the converted error, once.
use std::{cell::Cell, error::Error, fmt};

#[derive(Debug)]
struct Low<'a>(&'a Cell<u8>);

impl fmt::Display for Low<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("low")
    }
}
impl Error for Low<'_> {}
impl Drop for Low<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn check(x: u8, drops: &Cell<u8>) -> Result<u8, Box<dyn Error + '_>> {
    if x == 0 {
        Err(Low(drops))?;
    }
    Ok(x)
}

fn main() {
    let x = esbmc::any_u8();
    let drops = Cell::new(0);
    let result = check(x, &drops);
    assert!(drops.get() == 0);
    drop(result);
    assert!(drops.get() == (x == 0) as u8, "drops");
}
