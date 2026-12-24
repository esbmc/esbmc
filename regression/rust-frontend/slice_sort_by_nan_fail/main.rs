fn main() {
    let mut v = [esbmc::any_f32(), esbmc::any_f32()];
    v.sort_by(|x, y| x.partial_cmp(y).unwrap());
}
