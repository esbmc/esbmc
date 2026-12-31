fn get() -> &'static [u8; 2] {
    &[1, 2]
}

fn main() {
    let g = get();
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    assert!(g[i] == 1);
}
