use std::fmt::{Debug, Formatter, Result as Written};

struct Fault(u8);
impl Debug for Fault {
    fn fmt(&self, _: &mut Formatter) -> Written {
        assert!(self.0 == 0);
        Ok(())
    }
}

// Fails natively: std prints the error after `main`.
fn main() -> Result<(), Fault> {
    Err(Fault(1))
}
