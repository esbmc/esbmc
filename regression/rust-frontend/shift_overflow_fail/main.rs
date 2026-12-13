fn main() {
    let val = esbmc::any_u64();
    let dist = esbmc::any_i32();
    esbmc::assume(dist < 0);
    let _ = val << dist;
}
