use std::fmt::Write;

struct P(u8);
impl std::fmt::Display for P {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        assert!(self.0 != 7);
        f.write_str("p")
    }
}
fn main() {
    let mut s = String::new();
    write!(s, "{}", P(esbmc::any_u8())).unwrap();
    assert!(s.len() == 1);
}
