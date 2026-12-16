fn main() {
    let x = esbmc::any_i8();
    assert!(x.reverse_bits() != x);
}
