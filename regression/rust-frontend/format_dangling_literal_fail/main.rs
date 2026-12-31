// Without a placeholder the text fills its buffer.
fn main() {
    let mut s = format!("abc");
    let first = s.as_ptr();
    s.push('d');
    assert!(unsafe { *first } == b'a');
}
