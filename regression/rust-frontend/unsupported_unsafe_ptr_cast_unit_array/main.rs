fn main() {
    let a = [(); 4];
    let p = a.as_ptr() as *const u8;
    let _ = p;
}
