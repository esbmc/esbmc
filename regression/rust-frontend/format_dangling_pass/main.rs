// std starts with room for twice the literal text, here four bytes.
fn main() {
    let n = 5u32;
    let mut s = format!("ab{n}");
    let digit = unsafe { s.as_ptr().add(2) };
    s.push('c');
    assert!(unsafe { *digit } == b'5');
}
