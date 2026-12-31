fn main() {
    let a = Box::new(esbmc::any_i64());
    let b = a.clone();
    std::mem::forget(b);
}
