fn main() {
    let x = f32::NAN;
    let r = unsafe { x.to_int_unchecked::<u8>() };
    let _ = r;
}
