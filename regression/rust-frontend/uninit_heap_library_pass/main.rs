fn total(s: &[u32]) -> u32 {
    let mut sum = 0u32;
    for x in s {
        sum = sum.wrapping_add(*x);
    }
    sum
}

fn main() {
    let mut v = vec![1u32, 2];
    v.reserve_exact(1);
    unsafe {
        v.as_mut_ptr().add(2).write(3);
        v.set_len(3);
    }
    v.insert(0, 4);
    v.swap(0, 3);
    assert!(total(&v) == 10);
}
