fn main() {
    let a = unsafe { 1.0e30f64.to_int_unchecked::<u128>() };
    assert!(a == 1000000000000000019884624838656u128);
    let b = unsafe { (-0.5f64).to_int_unchecked::<u128>() };
    assert!(b == 0);
    let c = unsafe { 3.4028235e38f32.to_int_unchecked::<u128>() };
    assert!(c == 340282346638528859811704183484516925440u128);
    let d = unsafe { (-170141183460469231731687303715884105728.0f64).to_int_unchecked::<i128>() };
    assert!(d == i128::MIN);
    let e = unsafe { 1.7014117e38f32.to_int_unchecked::<i128>() };
    assert!(e == 170141173319264429905852091742258462720i128);
}
