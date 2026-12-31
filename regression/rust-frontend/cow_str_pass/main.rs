use std::borrow::Cow;

fn label(n: u8) -> Cow<'static, str> {
    match n {
        0 => "zero".into(),
        1 => Cow::Borrowed("one"),
        _ => Cow::Owned(String::from("many")),
    }
}

fn check(n: u8, text: &str) {
    let c = label(n);
    assert_eq!(matches!(c, Cow::Borrowed(_)), n < 2);
    assert!(c.len() == text.len() && c.as_bytes()[0] == text.as_bytes()[0]);
    assert!(c.into_owned() == text);
}

// One call per arm of `label` keeps the text constant, which Z3 needs to finish in time.
fn main() {
    match esbmc::any_u8() {
        0 => check(0, "zero"),
        1 => check(1, "one"),
        n => check(n, "many"),
    }
}
