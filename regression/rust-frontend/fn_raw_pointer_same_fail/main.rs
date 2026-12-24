// Two casts of one function may give different addresses.
fn a() {}

fn main() {
    let first = a as usize;
    let second = a as usize;
    assert!(first == second);
}
