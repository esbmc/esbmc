// `for x in &v` visits every element once, in order, and leaves `v` usable.
fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_bool() as u8;
    let v = vec![a, b, 3];
    let mut seen = [0u8; 3];
    let mut count = 0;
    for x in &v {
        seen[count] = *x;
        count += 1;
    }
    assert!(count == 3);
    assert!(seen[0] == a && seen[1] == b && seen[2] == 3);
    assert!(v.len() == 3);
}
