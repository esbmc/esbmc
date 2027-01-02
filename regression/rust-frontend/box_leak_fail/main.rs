// `mem::forget` skips the drop, so the box's object leaks.
fn main() {
    let b = Box::new(esbmc::any_u8());
    std::mem::forget(b);
}
