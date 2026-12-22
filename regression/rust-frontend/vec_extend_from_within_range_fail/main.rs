fn main() {
    let mut v = vec![1u8, 2];
    let end = esbmc::any_usize();
    v.extend_from_within(..end);
}
