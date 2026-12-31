use std::fmt;

struct P(f64);
impl fmt::Display for P {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
fn main() {
    assert!(format!("{}", P(1.5)) == "1.5");
}
