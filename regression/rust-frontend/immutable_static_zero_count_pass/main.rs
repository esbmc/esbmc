static X: [u32; 2] = [5, 6];

fn main() {
    let y = [3u32; 2];
    let n = esbmc::any_usize();
    esbmc::assume(n < 2);
    let mut z = [0u32; 2];
    let p = if n == 0 {
        &raw const X as *mut u32
    } else {
        &raw mut z as *mut u32
    };
    unsafe {
        std::ptr::copy_nonoverlapping(y.as_ptr(), p, n);
        std::ptr::copy(y.as_ptr(), p, n);
        std::ptr::write_bytes(p, 1, n);
    }
    assert!(X[0] == 5 && z[1] == 0);
}
