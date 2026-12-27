use std::fmt;

struct Options;
impl fmt::Display for Options {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(f.width() == Some(6));
        assert!(f.precision().is_none());
        assert!(f.fill() == '*');
        assert!(matches!(f.align(), Some(fmt::Alignment::Center)));
        assert!(f.sign_plus() && f.alternate() && f.sign_aware_zero_pad());
        assert!(!f.sign_minus());
        f.write_str("o")
    }
}
struct Plain;
impl fmt::Display for Plain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(f.width().is_none() && f.align().is_none() && f.fill() == ' ');
        assert!(!f.sign_plus() && !f.alternate() && !f.sign_aware_zero_pad());
        assert!(f.width() == Some(0));
        f.write_str("p")
    }
}
fn main() {
    assert!(format!("{Options:*^+#06}") == "o");
    assert!(format!("{Plain}") == "p");
}
