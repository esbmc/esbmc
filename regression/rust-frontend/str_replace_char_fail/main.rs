fn main() {
    let n = esbmc::any_usize();
    assert!("\u{e9}".replace('\u{e9}', "e").len() != n);
}
