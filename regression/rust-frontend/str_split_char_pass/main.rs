fn main() {
    let mut it = "a,bc,,\u{20ac}".split(',');
    assert!(it.next() == Some("a"));
    assert!(it.next() == Some("bc"));
    assert!(it.next() == Some(""));
    assert!(it.next() == Some("\u{20ac}"));
    assert!(it.next() == None);
    let mut n = 0;
    for _ in "x,y,z".split(',') {
        n += 1;
    }
    assert!(n == 3);
}
