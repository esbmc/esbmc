use std::fmt;

struct P(u8);
impl fmt::Display for P {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        assert!(self.0 != 7);
        write!(f, "{}", self.0)
    }
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n > 7);
    println!("p = {}", P(n));
}
