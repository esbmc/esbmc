fn main() {
    let v: Vec<u8> = Vec::new();
    let mut visited = false;
    for _ in v {
        visited = true;
    }
    assert!(!visited);
}
