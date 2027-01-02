use std::alloc::{alloc_zeroed, dealloc, realloc, Layout};

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= 1 << 16);
    let i = esbmc::any_usize();
    esbmc::assume(i < n);
    let x = 7u32;
    unsafe {
        let old = Layout::array::<Option<&u32>>(n).unwrap();
        let p = alloc_zeroed(old) as *mut Option<&u32>;
        *p.add(i) = Some(&x);
        let new = Layout::array::<Option<&u32>>(2 * n).unwrap();
        let q = realloc(p as *mut u8, old, new.size()) as *mut Option<&u32>;
        assert!((*q.add(i)).is_some_and(|r| *r == 7));
        dealloc(q as *mut u8, new);
    }
}
