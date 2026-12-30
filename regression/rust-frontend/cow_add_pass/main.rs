// `+` and `+=` borrow the other text if the left one is empty, and own a copy otherwise.
use std::borrow::Cow;

fn check(left: &str, sum: &str, longer: &str) {
    let mut c = Cow::Borrowed(left);
    c += "";
    assert!(matches!(c, Cow::Borrowed(_)));
    c += "c";
    assert!(matches!(c, Cow::Borrowed(_)) == left.is_empty());
    assert!(c == sum);
    let d = c + Cow::Owned(String::from("d"));
    assert!(matches!(d, Cow::Owned(_)));
    assert!(d == longer);
    let e = Cow::Borrowed("") + d;
    assert!(matches!(e, Cow::Owned(_)) && e == longer);
}

fn main() {
    if esbmc::any_bool() {
        check("", "c", "cd");
    } else {
        check("ab", "abc", "abcd");
    }
}
