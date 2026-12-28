use std::cmp::Ordering::{self, *};
use std::hint;
fn binary_search_by<'a, T, F>(this: &'a [T], mut f: F) -> Result<usize, usize>
where
    F: FnMut(&'a T) -> Ordering,
{
    let mut size = this.len();
    if size == 0 {
        return Err(0);
    }
    let mut base = 0usize;
    esbmc::loop_invariant(|| size >= 1 && size <= this.len() && base <= this.len() - size);
    while size > 1 {
        let half = size / 2;
        let mid = base + half;
        let cmp = f(unsafe { this.get_unchecked(mid) });
        base = hint::select_unpredictable(cmp == Greater, base, mid);
        size -= half;
    }
    let cmp = f(unsafe { this.get_unchecked(base) });
    if cmp == Equal {
        unsafe { hint::assert_unchecked(base < this.len()) };
        Ok(base)
    } else {
        let result = base + (cmp == Less) as usize;
        unsafe { hint::assert_unchecked(result <= this.len()) };
        Err(result)
    }
}
fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n > 0 && n <= 16);
    let v = unsafe {
        let p = std::alloc::alloc(std::alloc::Layout::from_size_align_unchecked(4 * n, 4));
        std::slice::from_raw_parts(p as *const u32, n)
    };
    let order = |_: &u32| match (esbmc::any_bool(), esbmc::any_bool()) {
        (true, true) => Less,
        (true, false) => Equal,
        _ => Greater,
    };
    match binary_search_by(v, order) {
        Ok(i) => assert!(i < n),
        Err(i) => assert!(i <= n),
    }
}
