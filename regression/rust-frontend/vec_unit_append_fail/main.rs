// The appended elements count.
fn main() {
    let mut v: Vec<()> = Vec::new();
    v.push(());
    let mut w: Vec<()> = Vec::new();
    w.push(());
    v.append(&mut w);
    assert!(v.len() == 1);
}
