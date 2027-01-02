use std::alloc::{alloc_zeroed, Layout};

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 2 && n <= 1 << 20);
    let (i, j) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(i < n && j < n - 1);
    let bytes = unsafe {
        let p = alloc_zeroed(Layout::from_size_align_unchecked(n, 1));
        // The two bytes of `é`.
        *p.add(j) = 0xc3;
        *p.add(j + 1) = 0xa9;
        std::slice::from_raw_parts(p, n)
    };
    let text = unsafe { std::str::from_utf8_unchecked(bytes) };
    assert!(text.len() == n && text.as_bytes()[i] == bytes[i]);
}
