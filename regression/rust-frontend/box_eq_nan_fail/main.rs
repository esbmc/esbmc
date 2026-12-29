fn main() {
    let a = Box::new(esbmc::any_f32());
    assert!(a == a);
}
