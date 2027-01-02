// Two casts of one function may give different pointers.
fn a() {}

fn main() {
    let first = a as *const ();
    let second = a as *const ();
    assert!(first == second);
}
