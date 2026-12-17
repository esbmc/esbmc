fn main() {
    let a = [0u32; 8];
    let p = a.as_ptr();
    let _ = unsafe { p.add(1).offset_from_unsigned(p.add(2)) };
}
