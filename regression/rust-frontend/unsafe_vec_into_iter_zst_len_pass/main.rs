#[repr(align(4))]
struct Z;

fn main() {
    let n = esbmc::any_usize();
    let mut v: Vec<Z> = Vec::new();
    unsafe {
        v.set_len(n);
    }
    let mut it = v.into_iter();
    assert!(it.len() == n);
    assert!(it.next().is_some() == (n > 0));
    assert!(it.len() == n.saturating_sub(1));
}
