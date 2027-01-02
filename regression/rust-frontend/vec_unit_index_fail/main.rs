// An index past the length panics although every address is valid for a `()`.
fn main() {
    let mut v: Vec<()> = Vec::new();
    v.push(());
    let i = esbmc::any_usize();
    esbmc::assume(i <= 1);
    let _x = v[i];
}
