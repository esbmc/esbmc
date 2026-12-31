struct S {
    a: u32,
    b: [u32; 2],
}

fn main() {
    let mut b = Box::<S>::new_uninit();
    unsafe {
        let p = b.as_mut_ptr();
        (*p).a = 1;
        (*p).b = [1, 2];
        let r = &(*p).b;
        assert!((*p).a == 1 && r[0] == 1);
        let x = r[1];
        assert!(x == 2);
    }
}
