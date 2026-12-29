// Removing at the length panics although every address is valid for a `()`.
fn main() {
    let mut v: Vec<()> = Vec::new();
    v.insert(0, ());
    let i = esbmc::any_usize();
    esbmc::assume(i <= 1);
    v.remove(i);
}
