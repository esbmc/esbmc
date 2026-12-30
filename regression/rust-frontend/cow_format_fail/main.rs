use std::borrow::Cow;

fn main() {
    let c: Cow<str> = if esbmc::any_bool() { String::from("cd").into() } else { "ab".into() };
    assert!(format!("{c}!") == "ab!");
}
