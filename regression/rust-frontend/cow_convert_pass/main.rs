use std::borrow::Cow;

fn main() {
    let s = String::from("ab");
    let a: Cow<str> = Cow::from(&s);
    let b: Cow<str> = s.clone().into();
    assert!(matches!(a, Cow::Borrowed(_)) && matches!(b, Cow::Owned(_)));
    assert!(a == b && a == "ab" && "ab" == b && b == s);
    let c = b.clone();
    assert!(matches!(c, Cow::Owned(_)) && c.as_ptr() != b.as_ptr());
    assert!(matches!(a.clone(), Cow::Borrowed(p) if p.as_ptr() == s.as_ptr()));
    let t: String = c.into();
    assert!(t == "ab");
    assert!(a < Cow::Borrowed("b"));
    assert!(Cow::<str>::default().is_empty());
}
