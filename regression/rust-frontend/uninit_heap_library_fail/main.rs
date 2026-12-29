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
    // `reserve_exact` moved both elements but wrote no third one.
    unsafe { v.set_len(3) };
    let sum = total(&v);
    assert!(sum == sum);
}
