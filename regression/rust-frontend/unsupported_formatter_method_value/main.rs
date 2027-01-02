use std::fmt;

struct P(&'static str);
impl fmt::Display for P {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let write: fn(&str, &mut fmt::Formatter<'_>) -> fmt::Result = fmt::Display::fmt;
        write(self.0, f)
    }
}
fn main() {
    assert!(format!("{}", P("p")) == "p");
}
