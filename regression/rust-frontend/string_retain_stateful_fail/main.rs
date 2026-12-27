fn main() {
    let mut s = String::from("abcd");
    let mut calls = 0;
    s.retain(|c| {
        calls += 1;
        assert!(c as u32 == 'a' as u32 + calls - 1);
        calls % 2 == 0
    });
    assert!(calls == 4 && s.capacity() >= 4);
    assert!(s == "ac");
    s.push('e');
    assert!(s == "bde");
    s.retain(|_| true);
    assert!(s.len() == 3);
    s.retain(|_| false);
    assert!(s.is_empty());
}
