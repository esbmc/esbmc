use std::borrow::Cow;

fn main() {
    let mut c = Cow::Borrowed("ab");
    if esbmc::any_bool() {
        c.to_mut().push('c');
    }
    let d = c.clone();
    c = Cow::Borrowed("d");
    assert!(c.len() == 1 && d.len() >= 2);
}
