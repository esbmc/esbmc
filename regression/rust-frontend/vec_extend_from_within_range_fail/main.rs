fn main() {
    let mut v = vec![esbmc::any_u8(), 2];
    v.extend_from_within(..3);
}
