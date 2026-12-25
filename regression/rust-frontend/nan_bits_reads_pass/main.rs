// A NaN keeps its bits from one read to the next, and one constant has one value.
fn main() {
    let mut x = esbmc::any_f32();
    if esbmc::any_bool() {
        x = f32::NAN;
    }
    let p = (&raw const x).cast::<u32>();
    let q = p.cast::<u8>();
    let nans = [f32::NAN, f32::NAN];
    let r = nans.as_ptr().cast::<u32>();
    unsafe {
        let bits = *p;
        assert!(*p == bits);
        assert!(u32::from_le_bytes([*q, *q.add(1), *q.add(2), *q.add(3)]) == bits);
        assert!(*r == *r.add(1));
    }
}
