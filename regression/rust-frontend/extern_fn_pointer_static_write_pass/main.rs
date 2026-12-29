extern "C" {
    static mut COUNT: u32;
    fn step();
}

#[derive(Clone, Copy)]
struct Table {
    id: u8,
    step: unsafe extern "C" fn(),
}

static mut MINE: u32 = 4;

fn main() {
    let table = Table { id: 1, step };
    unsafe {
        (table.step)();
        COUNT = 2;
        let (count, mine) = (COUNT, MINE);
        assert!(count == 2 && mine == 4 && table.id == 1);
    }
}
