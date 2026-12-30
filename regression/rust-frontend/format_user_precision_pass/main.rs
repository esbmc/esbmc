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
struct Nested(Tag);
impl fmt::Display for Nested {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.1}{:.2}", self.0, "pqr")
    }
}
fn main() {
    assert!(format!("{:.0}", Nested(Tag("xyz"))).as_str() == "xpq");

    assert!(
        format!("{:.2}|{:4.1}|{}", Tag("xyz"), Tag("xyz"), Tag("xyz")).as_str() == "xy|x   |xyz"
    );
    // The inner `write!` has its own options, the call of `fmt` those of `f`.
    assert!(format!("{0}|{0:.0}|{0:.1}|{0:.3}", Digits(7)).as_str() == "7ab||7a|777ab");
    // A precision is not a width.
    assert!(Digits(7).to_string().as_str() == "7ab");
}
