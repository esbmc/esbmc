use std::mem::ManuallyDrop;

fn main() {
    let a = [esbmc::any_u32(), esbmc::any_u32(), esbmc::any_u32()];
    let mut v = ManuallyDrop::new(vec![a[0], a[1], a[2]]);
    let (p, len, capacity) = (v.as_mut_ptr(), v.len(), v.capacity());
    let mut w = unsafe {
        p.add(1).write(7);
        Vec::from_raw_parts(p, len, capacity)
    };
    w.push(9);
    assert!(w.len() == 4);
    assert!(w[0] == a[0] && w[1] == 7 && w[2] == a[2] && w[3] == 9);
}
