fn main() {
    let mut v: Vec<u32> = Vec::with_capacity(3);
    v.push(esbmc::any_u32());
    let spare = v.spare_capacity_mut();
    let n = spare.len();
    spare[n].write(7);
}
