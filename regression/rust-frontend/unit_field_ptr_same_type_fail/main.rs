fn main() {
    let a = [(7u8, ()); 4];
    let p = a.as_ptr();
    let q = unsafe { p.add(4) };
    let _ = unsafe { *q };
}
