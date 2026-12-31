use std::fmt;

struct Small(u8);
impl fmt::Display for Small {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 < 100 {
            f.write_str("small")
        } else {
            Err(fmt::Error)
        }
    }
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 100);
    let s = format!("{}", Small(n));
    assert!(s.len() == 5);
}
