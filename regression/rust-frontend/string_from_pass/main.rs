fn main() {
    let b = esbmc::any_bool();
    let s = if b { String::from("ab") } else { String::from("cde") };
    let n = if b { 2 } else { 3 };
    assert!(s.len() == n);
    assert!(!s.is_empty());
    let t: &str = s.as_str();
    assert!(t.as_bytes()[0] == if b { b'a' } else { b'c' });
    assert!(t.as_bytes()[n - 1] == if b { b'b' } else { b'e' });
    if b {
        assert!(s == "ab");
    } else {
        assert!(s == "cde");
    }

    let u = "hey".to_owned();
    assert!(u.len() == 3 && u.as_bytes()[2] == b'y');
    let w = "hello".to_string();
    assert!(w.len() == 5 && w.as_bytes()[4] == b'o');
    let v = [1u8, 2, 3].to_vec();
    assert!(v.len() == 3 && v[2] == 3);
    let x = [1i32, -2].to_vec();
    assert!(x[1] == -2);
}
