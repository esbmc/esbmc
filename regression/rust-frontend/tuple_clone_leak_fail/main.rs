fn main() {
    let a = (Box::new(esbmc::any_u8()), 1u8);
    std::mem::forget(a.clone());
}
