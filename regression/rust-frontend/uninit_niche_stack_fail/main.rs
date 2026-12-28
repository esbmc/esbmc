use std::mem::MaybeUninit;

fn main() {
    let u = MaybeUninit::<Option<&u32>>::uninit();
    let none = unsafe { (*u.as_ptr()).is_none() };
    let _n = none;
}
