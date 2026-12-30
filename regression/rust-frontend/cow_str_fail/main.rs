use std::borrow::Cow;

fn label(n: u8) -> Cow<'static, str> {
    match n {
        7 => Cow::Owned(String::from("seven")),
        _ => Cow::Borrowed("other"),
    }
}

fn main() {
    let c = label(esbmc::any_u8());
    assert!(c.as_bytes()[0] == b'o');
}
