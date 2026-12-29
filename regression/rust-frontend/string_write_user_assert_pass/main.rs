use std::fmt::{self, Write};

struct P(u8);
impl fmt::Display for P {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        assert!(self.0 != 7);
        f.write_str("p")
    }
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n != 7);
    let mut s = String::new();
    write!(s, "{}", P(n)).unwrap();
    assert!(s.len() == 1);
}
