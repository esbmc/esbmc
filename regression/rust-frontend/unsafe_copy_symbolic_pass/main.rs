use std::ptr;

fn main() {
    // A count symex cannot bound, over a buffer larger than any unwinding.
    let n = esbmc::any_usize();
    esbmc::assume(n <= 64);
    let mut src = [0u8; 64];
    let mut j = 0;
    while j < 64 {
        src[j] = j as u8;
        j += 1;
    }
    let mut dst = [0xffu8; 64];
    unsafe { ptr::copy(src.as_ptr(), dst.as_mut_ptr(), n) };
    let i = esbmc::any_usize();
    esbmc::assume(i < 64);
    if i < n {
        assert!(dst[i] == i as u8);
    } else {
        assert!(dst[i] == 0xff);
    }
}
