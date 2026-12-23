// The second push happens on one path only, so the length can be 2.
fn main() {
    let mut v: Vec<()> = Vec::new();
    v.push(());
    if esbmc::any_bool() {
        v.push(());
    }
    assert!(v.len() == 1);
}
