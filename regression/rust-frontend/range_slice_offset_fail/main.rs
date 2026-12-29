fn main() {
    let a = [1u32, 2, 3, 4];
    let i = esbmc::any_usize();
    esbmc::assume(i < 4);
    let s = &a[i..];
    assert!(s[0] == a[0], "tail starts at the head");
}
