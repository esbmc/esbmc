// `format!` leaves more room than std does, so that this `push_str` does not move
// the text and the read of the old buffer is not reported.
fn main() {
    let n = 5u32;
    let mut s = format!("{n}");
    let digit = s.as_ptr();
    s.push_str("abcdefgh");
    assert!(unsafe { *digit } == b'5');
}
