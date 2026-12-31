#[derive(Debug)]
struct Fault(#[allow(dead_code)] u8);
impl Drop for Fault {
    fn drop(&mut self) {
        assert!(self.0 == 0);
    }
}

// Fails natively: std drops the error after `main`.
fn main() -> Result<(), Fault> {
    Err(Fault(1))
}
