use std::cell::Cell;

struct Counted<'a>(u32, &'a Cell<u32>);

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.1.set(self.1.get() + self.0);
    }
}

fn main() {
    let x = esbmc::any_u8();
    let dropped = Cell::new(0u32);

    let a: [Counted; 3] = std::array::from_fn(|i| Counted(i as u32 + 1, &dropped));
    assert!(dropped.get() == 0);
    let values = a.map(|c| c.0);
    assert!(values[2] == 3 && dropped.get() == 6);

    {
        let moved = [Counted(x as u32, &dropped)].map(|c| {
            let next = c.0 + 1;
            (c, Counted(next, &dropped))
        });
        assert!(moved[0].1 .0 == x as u32 + 1 && dropped.get() == 6);
    }
    let dropped = dropped.get();
    // The mapped array adds 2 * x + 1.
    assert!(dropped == 6 + 2 * x as u32);

    let boxes = [x, 1].map(|v| Box::new(v));
    assert!(*boxes[0] == x);
    assert!(boxes.map(|b| *b)[1] == 1);
}
