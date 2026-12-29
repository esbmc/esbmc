use std::ptr;

fn main() {
    // Overlapping ranges at a symbolic distance: memmove semantics.
    let k = esbmc::any_usize();
    esbmc::assume(k >= 1 && k <= 8);
    let mut buf = [0u8; 16];
    let mut m = 0;
    while m < 16 {
        buf[m] = m as u8;
        m += 1;
    }
    let p = buf.as_mut_ptr();
    unsafe { ptr::copy(p as *const u8, p.add(k), 8) };
    let t = esbmc::any_usize();
    esbmc::assume(t < 16);
    if t < k {
        assert!(buf[t] == t as u8);
    } else if t < k + 8 {
        assert!(buf[t] == (t - k) as u8);
    } else {
        assert!(buf[t] == t as u8);
    }
}
