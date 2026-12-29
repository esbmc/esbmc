use std::fmt;

struct Tag(&'static str);
impl fmt::Display for Tag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.0)
    }
}
struct Digits(u8);
impl fmt::Display for Digits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut left = f.precision().unwrap_or(1);
        while left > 0 {
            write!(f, "{}", self.0)?;
            left -= 1;
        }
        fmt::Display::fmt("ab", f)
    }
}
fn main() {
    assert!(format!("{:.2}", Tag("xyz")).as_str() == "xy");
    assert!(format!("{:.0}", Digits(7)).as_str() == "7ab");
}
