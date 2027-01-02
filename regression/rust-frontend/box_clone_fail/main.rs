fn main() {
    let x = esbmc::any_u32();
    let a = Box::new(x);
    let b = a.clone();
    assert!(*a != *b);
}
