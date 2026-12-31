use std::fmt;

struct P(u8);
impl fmt::Debug for P {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == 9 {
            Err(fmt::Error)
        } else {
            Ok(())
        }
    }
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 9);
    dbg!(P(n));
}
