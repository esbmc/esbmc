use std::rc::Rc;

fn main() {
    let s: Rc<str> = Rc::from("ab");
    let t: Rc<str> = Rc::from(String::from("ab"));
    assert!(s.len() == 2 && *s == *t);
    let b: Rc<[u8]> = s.into();
    assert!(b.len() == 2 && b[1] == b'b');
}
