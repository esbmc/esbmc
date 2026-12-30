use std::borrow::Cow;

fn shout(c: Cow<str>) -> bool {
    format!("{c}!") == "ab!"
}

fn main() {
    let same = if esbmc::any_bool() { shout(String::from("cd").into()) } else { shout("ab".into()) };
    assert!(same);
}
