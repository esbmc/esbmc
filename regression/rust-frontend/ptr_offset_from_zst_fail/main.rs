fn main() {
    let a = [(); 3];
    let p = a.as_ptr();
    let d = unsafe { p.add(2).offset_from(p) };
    assert!(d == 2);
}
