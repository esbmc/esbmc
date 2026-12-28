#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u32,
}

fn main() {
    let v: Vec<[Padded; 2]> = Vec::with_capacity(1);
    let p = v.as_ptr() as *mut Padded;
    unsafe {
        for i in 0..2 {
            // The padding between the fields stays uninitialised.
            (*p.add(i)).a = 1;
            (*p.add(i)).b = 2;
        }
        let all = (p as *const [Padded; 2]).read();
        assert!(all[0].a == 1 && all[1].b == 2);
    }
}
