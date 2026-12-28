#[repr(align(4))]
struct Z;

fn main() {
    let n = esbmc::any_usize();
    let mut v: Vec<Z> = Vec::new();
    unsafe {
        v.set_len(n);
    }
    let mut it = v.into_iter();
    it.next();
    assert!(it.len() < usize::MAX - 1);
}
