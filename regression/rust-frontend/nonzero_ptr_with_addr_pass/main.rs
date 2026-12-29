use std::num::NonZeroUsize;
use std::ptr::NonNull;

fn main() {
    let mut x = esbmc::any_u32();
    let p = NonNull::new(&mut x as *mut u32).unwrap();
    let a = NonZeroUsize::new(esbmc::any_usize() | 1).unwrap();
    assert!(p.with_addr(a).addr() == a);
    assert!(p.map_addr(|_| a).addr() == a);
    assert!(p.map_addr(|a| a) == p);
}
