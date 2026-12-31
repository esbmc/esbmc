const TABLE: [u8; 4] = [10, 20, 30, 40];

fn main() {
    let i = esbmc::any_u8();
    esbmc::assume(i < 4);
    assert!(TABLE[i as usize] != 30);
}
