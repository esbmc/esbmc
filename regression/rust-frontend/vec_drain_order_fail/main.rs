fn main() {
    let mut v = vec![1u8, 2, 3];
    let (start, end) = (2, 1);
    v.drain(start..end);
}
