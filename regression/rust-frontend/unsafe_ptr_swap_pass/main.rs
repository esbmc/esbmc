use std::ptr;

fn main() {
    let mut a = [1u32, 2, 3];
    let i: usize = esbmc::any_usize();
    let j: usize = esbmc::any_usize();
    esbmc::assume(i < 3 && j < 3);
    let (before_i, before_j) = (a[i], a[j]);
    let p = a.as_mut_ptr();
    unsafe { ptr::swap(p.add(i), p.add(j)) };
    assert!(a[i] == before_j);
    assert!(a[j] == before_i);
    if i != j {
        assert!(a[i] != before_i || before_i == before_j);
    }
}
