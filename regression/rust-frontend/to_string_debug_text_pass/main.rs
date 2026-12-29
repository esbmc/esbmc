use std::fmt;

struct Name(&'static str);
impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.0, f)?;
        write!(f, "{:?}", '\0')
    }
}
fn main() {
    assert!(Name("a\\").to_string() == "\"a\\\\\"'\\0'");
}
