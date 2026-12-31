#[derive(Clone, Copy)]
struct Row {
    tag: u16,
    cells: [(bool, u8); 3],
}

fn main() {
    let mut v: Vec<[Row; 2]> = Vec::with_capacity(1);
    let p = v.as_mut_ptr();
    let k = esbmc::any_usize();
    esbmc::assume(k < 3);
    unsafe {
        for i in 0..3 {
            (*p)[1].cells[i].0 = true;
            (*p)[1].cells[i].1 = 5;
        }
        // Row 0 and the tag of row 1 stay uninitialised.
        assert!((*p)[1].cells[k].0);
        assert!((*p)[1].cells[k].1 == 5);
    }
}
