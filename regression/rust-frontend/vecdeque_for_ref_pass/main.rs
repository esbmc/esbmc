use std::collections::VecDeque;

// The ring wraps: `b` sits at the end of the buffer, `a` at its start.
fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_bool() as u8;
    let mut d = VecDeque::new();
    d.push_back(a);
    d.push_front(b);
    for x in &mut d {
        *x ^= 1;
    }
    let mut seen = [0u8; 2];
    let mut count = 0;
    for x in &d {
        seen[count] = *x;
        count += 1;
    }
    assert!(count == 2);
    assert!(seen[0] == (b ^ 1) && seen[1] == a ^ 1);
}
