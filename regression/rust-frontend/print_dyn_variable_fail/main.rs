use std::fmt::{self, Debug};

struct P(u8);
impl Debug for P {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(self.0 != 7);
        f.write_str("p")
    }
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n > 6);
    let p = P(n);
    let object: &dyn Debug = &p;
    println!("{:?}", object);
}
