fn main() {
    let x = [1u8, 2, 3, 4];
    let mut n = 0u8;
    let mut f = move || {
        n += 1;
        let p = &raw const x as *mut u8;
        unsafe { std::ptr::write_bytes(p.add(2), n, 2) };
        x[3]
    };
    assert!(f() == 1);
}
