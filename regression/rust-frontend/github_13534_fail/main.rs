fn main() {
    let mut v: Vec<Option<&u32>> = Vec::with_capacity(1);
    unsafe { v.set_len(1) };
    let none = v[0].is_none();
    let _n = none;
}
