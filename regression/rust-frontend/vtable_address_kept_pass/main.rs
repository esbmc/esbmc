// None of these casts accesses a vtable's address as another value.
use std::mem::MaybeUninit;

trait T {
    fn get(&self) -> u32;
}

impl T for u32 {
    fn get(&self) -> u32 {
        *self
    }
}

impl T for u8 {
    fn get(&self) -> u32 {
        *self as u32 + 1
    }
}

fn main() {
    let (x, y) = (esbmc::any_u8(), 7u32);

    let pair: [&(dyn T + Sync); 2] = [&y, &x];
    let first = &raw const pair as *const &dyn T;
    let second = unsafe { *first.add(1) };
    assert!(second.get() == x as u32 + 1);

    let mut slot = MaybeUninit::<&dyn T>::uninit();
    unsafe { (&raw mut slot as *mut &dyn T).write(&x) };
    assert!(unsafe { slot.assume_init() }.get() == x as u32 + 1);

    let concrete = second as *const dyn T as *const u8;
    assert!(unsafe { *concrete } == x);
}
