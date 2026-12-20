fn main() {
    let a = [(7u8, ()); 4];
    let p = a.as_ptr();
    let q = unsafe { p.byte_add(5) };
    let _ = q;
}
