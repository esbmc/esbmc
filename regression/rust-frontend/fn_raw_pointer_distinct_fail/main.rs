// The two functions have the same body, so rustc may give them one address.
fn a() {}

fn b() {}

fn main() {
    let first = a as *const () as usize;
    let second = b as usize;
    assert!(first != second);
}
