fn main() {
    let a = [1u16, 2, 3, 4];
    let p = a.as_ptr();
    unsafe {
        let d = p.add(1).offset_from(p.add(3));
        assert!(d == 2);
    }
}
