use std::ptr;

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 64);
    let mut src = [0u32; 64];
    let mut j = 0;
    while j < 64 {
        src[j] = j as u32 * 3;
        j += 1;
    }
    let mut dst = [1u32; 64];
    unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), n) };
    let i = esbmc::any_usize();
    esbmc::assume(i < 64);
    if i < n {
        assert!(dst[i] == i as u32 * 3);
    } else {
        assert!(dst[i] == 1);
    }

    // Two halves of one buffer never overlap for a count of at most 8.
    let c = esbmc::any_usize();
    esbmc::assume(c <= 8);
    let mut buf = [5u8; 16];
    let q = buf.as_mut_ptr();
    unsafe { ptr::copy_nonoverlapping(q as *const u8, q.add(8), c) };
    assert!(buf[8] == 5);
}
