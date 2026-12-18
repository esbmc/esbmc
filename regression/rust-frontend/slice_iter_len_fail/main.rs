fn main() {
    let a = [0u32; 5];
    let i = esbmc::any_usize();
    esbmc::assume(i <= 5);
    let mut it = a[i..].iter();
    it.next();
    assert!(it.len() != 2, "two elements remain");
}
