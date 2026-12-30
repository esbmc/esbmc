use std::alloc::{alloc_zeroed, dealloc, Layout};

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= isize::MAX as usize);
    let i = esbmc::any_usize();
    esbmc::assume(i < n);
    unsafe {
        let layout = Layout::from_size_align_unchecked(n, 1);
        let p = alloc_zeroed(layout);
        *p.add(n - 1) = 1;
        assert!(*p.add(i) == 0);
        dealloc(p, layout);
    }
}
