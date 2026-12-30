// `+` and `+=` borrow the other text if the left one is empty, and own a copy otherwise.
use std::borrow::Cow;

fn main() {
    let n = esbmc::any_u8();
    let left = if n == 0 { "" } else { "ab" };
    let mut c = Cow::Borrowed(left);
    c += "";
    assert!(matches!(c, Cow::Borrowed(_)));
    c += "c";
    assert_eq!(matches!(c, Cow::Borrowed(_)), n == 0);
    assert!(c == if n == 0 { "c" } else { "abc" });
    let d = c + Cow::Owned(String::from("d"));
    assert!(matches!(d, Cow::Owned(_)));
    assert!(d == if n == 0 { "cd" } else { "abcd" });
    let e = Cow::Borrowed("") + d;
    assert!(e.len() == if n == 0 { 2 } else { 4 });
}
