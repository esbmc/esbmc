#[repr(align(4))]
struct Z;

fn main() {
    // A slice of zero-sized elements of any length, up to `usize::MAX`.
    let n = esbmc::any_usize();
    let s: &[Z] = unsafe { std::slice::from_raw_parts(std::ptr::dangling(), n) };
    let mut it = s.iter();
    let i = esbmc::any_usize();
    let x = it.nth(i);
    assert!(x.is_some() == (i <= n));
}
