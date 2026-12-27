use std::fmt;

struct P;
impl fmt::Display for P {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad_integral(true, "", "1")
    }
}
fn main() {
    assert!(format!("{P}").len() == 1);
}
