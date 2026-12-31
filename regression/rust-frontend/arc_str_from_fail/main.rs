use std::sync::Arc;

fn main() {
    let s: Arc<str> = Arc::from("ab");
    let t: Arc<str> = Arc::from(String::from("ab"));
    assert!(s.len() == 2 && *s == *t);
    let b: Arc<[u8]> = s.into();
    assert!(b.len() == 2 && b[1] == b'a');
}
