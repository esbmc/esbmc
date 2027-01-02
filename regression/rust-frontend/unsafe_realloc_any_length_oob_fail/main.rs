use std::alloc::{alloc_zeroed, dealloc, realloc, Layout};

fn main() {
    let (n, m) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(n >= 1 && n <= 1 << 16 && m >= 1 && m <= 1 << 16);
    let i = esbmc::any_usize();
    esbmc::assume(i < n && i == m);
    unsafe {
        let old = Layout::array::<u64>(n).unwrap();
        let p = alloc_zeroed(old) as *mut u64;
        *p.add(i) = 7;
        let q = realloc(p as *mut u8, old, m * 8) as *mut u64;
        assert!(*q.add(i) == 7);
        dealloc(q as *mut u8, Layout::array::<u64>(m).unwrap());
    }
}
