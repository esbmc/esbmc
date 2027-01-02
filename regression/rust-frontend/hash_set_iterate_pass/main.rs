use std::collections::HashSet;

fn main() {
    let s: HashSet<u8> = [1, 2].into_iter().collect();
    let mut sum = 0;
    for k in &s {
        sum += k;
    }
    assert!(sum == 3 && s.iter().len() == 2);
    let first = *s.iter().next().unwrap();
    assert!(s.into_iter().next() == Some(first));
}
