fn main() {
    let mut s = String::from("ab");
    s.retain(|c| {
        assert!(c != 'b');
        true
    });
}
