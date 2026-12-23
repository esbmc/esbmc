// `insert`, `remove` and `swap_remove` shift no bytes, whatever the length.
fn main() {
    let mut v: Vec<()> = Vec::new();
    let n = esbmc::any_usize();
    esbmc::assume(n < usize::MAX);
    // A `()` needs no initialisation.
    unsafe { v.set_len(n) };
    let i = esbmc::any_usize();
    esbmc::assume(i <= n);
    v.insert(i, ());
    assert!(v.len() == n + 1);
    assert!(v.remove(i) == ());
    assert!(v.len() == n);
    if i < n {
        assert!(v.swap_remove(i) == ());
        assert!(v.len() == n - 1);
    }
}
