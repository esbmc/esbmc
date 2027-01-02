fn main() {
    let halves = [esbmc::any_u16(); 4];
    // The array is 8 bytes long but aligned to 2.
    assert_eq!(core::mem::align_of_val(&halves), 8);
}
