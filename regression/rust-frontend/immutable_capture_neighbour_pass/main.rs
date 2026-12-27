fn main() {
    let x = [1u8, 2];
    let mut n = [3u8, 4];
    let y = [5u8, 6];
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    let mut f = move |v: u8| {
        let p = &raw mut n as *mut u8;
        unsafe {
            p.add(i).write(v);
            std::ptr::copy_nonoverlapping(y.as_ptr(), p, 2);
            std::ptr::write_bytes(p.add(i), v, 1);
            std::ptr::copy(p, x.as_ptr() as *mut u8, 0);
        }
        (x, n[i], y)
    };
    assert!(f(9) == ([1, 2], 9, [5, 6]));
}
