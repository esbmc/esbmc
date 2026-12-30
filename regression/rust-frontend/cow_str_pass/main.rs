use std::borrow::Cow;

fn label(n: u8) -> Cow<'static, str> {
    match n {
        0 => "zero".into(),
        1 => Cow::Borrowed("one"),
        _ => Cow::Owned(String::from("many")),
    }
}

fn main() {
    let n = esbmc::any_u8();
    let c = label(n);
    assert_eq!(matches!(c, Cow::Borrowed(_)), n < 2);
    assert!(c.len() == if n == 1 { 3 } else { 4 });
    let first = c.as_bytes()[0];
    assert!(first == if n == 0 { b'z' } else if n == 1 { b'o' } else { b'm' });
    assert!(label(1).into_owned() == "one" && label(2).into_owned() == "many");
}
