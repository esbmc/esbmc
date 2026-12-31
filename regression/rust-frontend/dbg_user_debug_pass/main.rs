use std::fmt;

struct P(u8);
impl fmt::Debug for P {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(f.alternate());
        assert!(self.0 != 7);
        write!(f, "{}", self.0)
    }
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n > 7);
    let p = dbg!(P(n));
    assert!(p.0 == n);
}
