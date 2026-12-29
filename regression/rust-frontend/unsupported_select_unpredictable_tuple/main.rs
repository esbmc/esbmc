fn main() {
    let c = esbmc::any_bool();
    let r = std::hint::select_unpredictable(c, (1u8, 2u8), (3u8, 4u8));
    assert!(r.0 == 1 || r.0 == 3);
}
