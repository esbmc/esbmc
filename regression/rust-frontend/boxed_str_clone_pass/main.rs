fn main() {
    let a: Box<str> = Box::from("ab");
    let b = a.clone();
    drop(a);
    let e: Box<str> = Box::default();
    assert!(b.len() == 2 && b.as_bytes()[1] == b'b');
    assert!(e.is_empty() && e.clone().len() == 0);
}
