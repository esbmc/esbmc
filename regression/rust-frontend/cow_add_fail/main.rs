use std::borrow::Cow;

fn main() {
    let left = if esbmc::any_bool() { "" } else { "ab" };
    let c = Cow::Borrowed(left) + "c";
    assert!(matches!(c, Cow::Owned(_)));
}
