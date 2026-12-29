// The capacity of std in the pinned toolchain, for the text that is left.
fn main() {
    let name = "a longer text";
    assert!(format!("{name}").capacity() == 13);
    assert!(format!("{name:.9}").capacity() == 9);
    assert!(format!("{name:.2}").capacity() == 8);
    assert!(format!("{name:.0}").capacity() == 0);
}
