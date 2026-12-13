fn main() {
    let val = esbmc::any_i16();
    let dist = esbmc::any_u32();
    esbmc::assume(dist > 15);
    let _ = val >> dist;
}
