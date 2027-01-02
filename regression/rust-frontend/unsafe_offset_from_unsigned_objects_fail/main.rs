fn main() {
    let a = [0u32; 2];
    let b = [0u32; 2];
    let _ = unsafe { a.as_ptr().add(1).offset_from_unsigned(b.as_ptr()) };
}
