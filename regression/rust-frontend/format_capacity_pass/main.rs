// The capacity of std in the pinned toolchain: twice the literal text, or nothing if the
// text starts with a placeholder and the rest is short, and then `Vec`'s growth.
fn main() {
    let n = 7u8;
    assert!(format!("{n}").capacity() == 8);
    assert!(format!("{n:>12}").capacity() == 16);
    assert!(format!("ab{n}").capacity() == 4);
    assert!(format!("abc{n:<5}").capacity() == 12);
}
