fn main() {
    let mut upper = 'ŉ'.to_uppercase();
    assert!(upper.next() == Some('ʼ'));
    assert!(upper.next_back() == Some('ŉ'));
}
