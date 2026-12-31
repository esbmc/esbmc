fn main() {
    let a = Box::new(esbmc::any_i64());
    let b = a.clone();
    assert!(*a == *b);
}
