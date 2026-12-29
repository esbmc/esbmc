fn main() {
    let x = esbmc::any_f32();
    let r = unsafe { x.to_int_unchecked::<i16>() };
    let _ = r;
}
