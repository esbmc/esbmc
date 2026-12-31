fn main() {
    let x = esbmc::any_f32();
    let r = unsafe { x.to_int_unchecked::<u128>() };
    let _ = r;
}
