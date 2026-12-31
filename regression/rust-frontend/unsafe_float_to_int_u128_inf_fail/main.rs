fn main() {
    let x = f32::INFINITY;
    let r = unsafe { x.to_int_unchecked::<u128>() };
    let _ = r;
}
