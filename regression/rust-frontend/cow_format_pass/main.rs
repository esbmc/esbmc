use std::borrow::Cow;

fn check(c: Cow<str>, text: &str) {
    assert!(format!("{c}{c:?}{c:>3}") == text);
    assert!(c.to_string() == c);
    println!("{c}");
}

fn main() {
    if esbmc::any_bool() {
        check(String::from("cd").into(), "cd\"cd\" cd");
    } else {
        check("ab".into(), "ab\"ab\" ab");
    }
}
