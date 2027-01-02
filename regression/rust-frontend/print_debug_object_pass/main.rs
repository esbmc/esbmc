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
    esbmc::assume(n > 7);
    println!("{1} {0:?}", &P(n) as &dyn Debug, n);
    let text = format!("{:?}", &n as &dyn Debug);
    assert!(!text.is_empty());
}
