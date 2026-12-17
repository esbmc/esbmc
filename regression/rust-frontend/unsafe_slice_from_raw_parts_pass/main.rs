use std::slice;

fn main() {
    let mut a = [1u8, 2, 3, 4];
    let n = esbmc::any_usize();
    esbmc::assume(n <= 4);
    let s = unsafe { slice::from_raw_parts_mut(a.as_mut_ptr(), n) };
    if n > 0 {
        s[0] = 9;
    }
    let t = unsafe { slice::from_raw_parts(a.as_ptr().add(1), 3) };
    assert!(t.len() == 3 && t[0] == 2 && t[2] == 4);
    assert!(a[0] == if n > 0 { 9 } else { 1 });

    let w = [10u32, 20, 30];
    let full = unsafe { slice::from_raw_parts(w.as_ptr(), 3) };
    assert!(full.len() == 3 && full[1] == 20);
    let empty = unsafe { slice::from_raw_parts(w.as_ptr().add(3), 0) };
    assert!(empty.is_empty());
}
