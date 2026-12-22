fn main() {
    let grow = esbmc::any_bool();
    let mut v = vec![1u8];
    if grow {
        v.push(2);
    }
    let mut sum = 0;
    for x in &v {
        sum += *x;
    }
    assert!(sum == 1);
}
