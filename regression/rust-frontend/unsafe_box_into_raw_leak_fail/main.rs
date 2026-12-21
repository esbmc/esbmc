fn main() {
    let x = esbmc::any_u32();
    let _p = Box::into_raw(Box::new(x));
}
