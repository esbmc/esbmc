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
        for i in 0..2 {
            (*p)[1].cells[i].0 = true;
            (*p)[1].cells[i].1 = 5;
        }
        // Cell 2 of row 1 was never written.
        let x = (*p)[1].cells[k].1;
        assert!(x == x);
    }
}
