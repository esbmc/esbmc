fn main() {
    let b = Some(esbmc::any_u8()).map(Box::new);
    std::mem::forget(b);
}
