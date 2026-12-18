fn main() {
    let a = esbmc::any_i32();
    let b = esbmc::any_i32();
    let _ = unsafe { a.unchecked_sub(b) };
}
