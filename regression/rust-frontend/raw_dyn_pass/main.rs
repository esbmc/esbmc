trait Shape {
    fn area(&self) -> u32;
}

struct Sq(u32);
struct Rect(u32, u32);

impl Shape for Sq {
    fn area(&self) -> u32 {
        self.0 * self.0
    }
}

impl Shape for Rect {
    fn area(&self) -> u32 {
        self.0 * self.1
    }
}

fn main() {
    let w = esbmc::any_u8() as u32;
    let sq = Sq(w);
    let rect = Rect(w, 2);
    let pick = esbmc::any_bool();
    let p: *const dyn Shape = if pick { &sq as *const Sq } else { &rect as *const Rect };
    let area = unsafe { (*p).area() };
    assert!(area == if pick { w * w } else { w * 2 });
    let q = p as *const dyn Shape;
    assert!(unsafe { (*q).area() } == area);
}
