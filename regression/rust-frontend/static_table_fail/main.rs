static TABLE: [(u8, u8); 3] = [(1, 2), (3, 4), (5, 6)];

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < TABLE.len());
    assert!(TABLE[i].0 < 5);
}
