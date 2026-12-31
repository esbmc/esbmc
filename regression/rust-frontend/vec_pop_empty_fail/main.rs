fn main() {
    let mut v: Vec<u8> = Vec::new();
    v.push(1);
    v.pop();
    let _ = v.pop().unwrap();
}
