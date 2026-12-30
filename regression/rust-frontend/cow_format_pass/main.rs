use std::borrow::Cow;

fn main() {
    let owned = esbmc::any_bool();
    let c: Cow<str> = if owned { String::from("cd").into() } else { "ab".into() };
    let text = format!("{c}{c:?}{c:>3}");
    assert!(text == if owned { "cd\"cd\" cd" } else { "ab\"ab\" ab" });
    assert!(c.to_string() == c);
    println!("{c}");
}
