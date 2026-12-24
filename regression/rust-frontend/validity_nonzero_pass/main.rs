use std::num::NonZero;

fn main() {
    let x = esbmc::any_i8();
    let option = unsafe { *(&x as *const i8 as *const Option<NonZero<i8>>) };
    assert!(option.is_none() == (x == 0));
    esbmc::assume(x != 0);
    let n = unsafe { *(&x as *const i8 as *const NonZero<i8>) };
    assert!(n.get() == x);
    let wide = esbmc::any_u128();
    esbmc::assume(wide != 0);
    let w = unsafe { *(&wide as *const u128 as *const NonZero<u128>) };
    assert!(w.get() == wide);
}
