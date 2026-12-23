// `(u8, ())` holds a `()` but has a byte: copying from past the end is
// undefined behaviour.
fn main() {
    let a = [(7u8, ()); 2];
    let mut b = [(0u8, ()); 1];
    unsafe {
        let end = a.as_ptr().add(2);
        std::ptr::copy_nonoverlapping(end, b.as_mut_ptr(), 1);
    }
}
