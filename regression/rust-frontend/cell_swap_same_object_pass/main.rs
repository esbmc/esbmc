use std::cell::Cell;

struct Pair {
    first: Cell<u8>,
    second: Cell<u32>,
    third: Cell<u32>,
}

fn main() {
    let a = Cell::new(esbmc::any_u8());
    let before = a.get();
    a.swap(&a);
    assert!(a.get() == before);

    let cells = [Cell::new((1u8, 10u32)), Cell::new((2, 20)), Cell::new((3, 30))];
    let (i, j) = (esbmc::any_u8() as usize, esbmc::any_u8() as usize);
    esbmc::assume(i < 3 && j < 3);
    let (x, y) = (cells[i].get(), cells[j].get());
    cells[i].swap(&cells[j]);
    assert!(cells[i].get() == y && cells[j].get() == x);

    let p = Pair { first: Cell::new(1), second: Cell::new(2), third: Cell::new(3) };
    p.second.swap(&p.third);
    assert!(p.first.get() == 1 && p.second.get() == 3 && p.third.get() == 2);
}
