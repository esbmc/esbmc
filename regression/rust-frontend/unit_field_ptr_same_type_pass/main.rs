fn main() {
    let a = [(7u8, ()); 4];
    let p = a.as_ptr();
    let q = unsafe { p.add(3) };
    let v = unsafe { *q };
    assert_eq!(v.0, 7);
}
