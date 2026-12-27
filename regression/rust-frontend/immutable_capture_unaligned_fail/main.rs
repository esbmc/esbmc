fn main() {
    let x = [0u8; 8];
    let mut n = 0u32;
    let mut f = move || {
        n += 1;
        let p = &raw const x as *mut u8;
        unsafe { p.add(1).cast::<u32>().write_unaligned(n) };
        x[1]
    };
    assert!(f() == 1);
}
