fn main() {
    let mut a = [1.5f64, 2.5, 3.5, 4.5, 5.5];
    a[1..4].rotate_right(1);
    assert!(a == [1.5, 4.5, 2.5, 3.5, 5.5]);
    let mut s = ["ab", "c", "def"];
    s.rotate_left(1);
    assert!(s[0].len() == 1 && s[1].len() == 3 && s[2].as_bytes()[1] == b'b');
}
