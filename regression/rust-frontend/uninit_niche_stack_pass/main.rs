use std::mem::MaybeUninit;

fn main() {
    let x = 5;
    let mut u = MaybeUninit::<Option<&u32>>::uninit();
    u.write(Some(&x));
    let r = unsafe { &*u.as_ptr() };
    assert!(r.is_some());
    assert!(*r.unwrap() == 5);
}
