use std::alloc::{alloc_zeroed, Layout};

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= 1 << 16);
    let i = esbmc::any_usize();
    esbmc::assume(i < n);
    let x = 7u32;
    let mut v = unsafe {
        let p = alloc_zeroed(Layout::array::<Option<&u32>>(n).unwrap());
        Vec::from_raw_parts(p as *mut Option<&u32>, n, n)
    };
    v[i] = Some(&x);
    v.reserve(1);
    assert!(v[i].is_some_and(|r| *r == 8));
}
