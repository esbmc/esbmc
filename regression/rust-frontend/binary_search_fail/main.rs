fn main() {
    let a: [u32; 4] = [1, 3, 5, 7];
    let x = esbmc::any_u32();
    if let Err(i) = a.binary_search(&x) {
        assert!(i < 4);
    }
}
