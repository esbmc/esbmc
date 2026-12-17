fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let _ = unsafe { a.unchecked_add(b) };
}
