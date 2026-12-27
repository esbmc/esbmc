// std makes room for four bytes, of which the text initialises three.
fn main() {
    let n = 5u8;
    let s = format!("ab{n}");
    let spare = unsafe { *s.as_ptr().add(3) };
    assert!(spare < 200 || spare >= 200);
}
