use std::marker::PhantomData;

#[repr(C)]
struct Guard<'a> {
    id: u32,
    data: PhantomData<&'a mut u32>,
}

extern "C" {
    fn start<'a>(x: &'a mut u32, guard: &mut Guard<'a>);
}

fn main() {
    let mut x = 1;
    let mut guard = Guard {
        id: 0,
        data: PhantomData,
    };
    unsafe { start(&mut x, &mut guard) };
    assert!(guard.id == 0);
}
