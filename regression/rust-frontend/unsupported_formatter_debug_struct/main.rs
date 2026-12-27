use std::fmt;

struct P;
impl fmt::Display for P {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("P").finish()
    }
}
fn main() {
    assert!(format!("{P}").len() == 1);
}
