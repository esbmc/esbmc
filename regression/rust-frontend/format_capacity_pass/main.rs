fn main() {
    let n = 17u8;
    let c = format!("abc{n}").capacity();
    assert!(c == 6);
    assert!(format!("{n}").capacity() == 8);
    assert!(format!("abc").capacity() == 3);
    assert!(n.to_string().capacity() == 2);
    assert!((-5i32).to_string().capacity() == 11);
}
