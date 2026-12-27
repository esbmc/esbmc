#[repr(align(4))]
struct Z;

fn main() {
    // A slice of zero-sized elements of any length, up to `usize::MAX`.
    let n = esbmc::any_usize();
    let s: &[Z] = unsafe { std::slice::from_raw_parts(std::ptr::dangling(), n) };
    let mut it = s.iter();
    assert!(it.len() == n);
    assert!(it.next().is_some() == (n > 0));
    assert!(it.len() == n.saturating_sub(1));
}
