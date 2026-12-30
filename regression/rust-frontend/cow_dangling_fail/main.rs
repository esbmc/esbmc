use std::borrow::Cow;

fn main() {
    let s = String::from("ab");
    let c: Cow<str> = Cow::Borrowed(unsafe { &*(s.as_str() as *const str) });
    if esbmc::any_bool() {
        drop(s);
    }
    assert!(c.as_bytes()[0] == b'a');
}
