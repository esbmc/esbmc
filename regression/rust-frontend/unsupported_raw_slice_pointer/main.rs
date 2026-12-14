fn main() {
    let a = [1u8, 2];
    let s: &[u8] = &a;
    let p = &raw const *s;
    let _ = p;
}
