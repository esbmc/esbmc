const TABLE: [(u8, bool); 4] = [(10, true), (20, true), (30, false), (40, true)];

fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 4);
    let mut i = 0;
    while i < n as usize {
        let entry = TABLE[i];
        assert!(entry.1 || entry.0 != 30);
        i += 1;
    }
}
