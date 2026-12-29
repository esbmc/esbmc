#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u32,
}

fn main() {
    let v: Vec<[Padded; 2]> = Vec::with_capacity(1);
    let p = v.as_ptr() as *mut Padded;
    unsafe {
        (*p).a = 1;
        (*p).b = 2;
        (*p.add(1)).a = 1;
        // Field `b` of the second element was never written.
        let all = (p as *const [Padded; 2]).read();
        assert!(all[0].a == 1);
    }
}
