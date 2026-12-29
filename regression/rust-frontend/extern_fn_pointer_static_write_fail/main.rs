extern "C" {
    static mut COUNT: u32;
    fn step();
}

#[derive(Clone, Copy)]
struct Table {
    id: u8,
    step: unsafe extern "C" fn(),
}

fn main() {
    let table = Table { id: 1, step };
    unsafe {
        COUNT = 1;
        (table.step)();
        let count = COUNT;
        assert!(count == 1);
    }
}
