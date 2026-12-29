fn main() {
    let name = "a longer text";
    assert!(format!("{name:.9}").capacity() == 13);
}
