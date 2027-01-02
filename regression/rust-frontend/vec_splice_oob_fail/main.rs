fn main() {
    let mut v = vec![1u8, 2];
    v.splice(1..3, [4]);
}
