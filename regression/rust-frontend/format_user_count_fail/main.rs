use std::fmt;

struct Tag(&'static str);
impl fmt::Display for Tag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Fails for the width that the caller passes.
        assert!(f.width() != Some(5));
        f.pad(self.0)
    }
}
fn main() {
    let n = 4;
    let _ = format!("{:1$}", Tag("a"), n + 1);
}
