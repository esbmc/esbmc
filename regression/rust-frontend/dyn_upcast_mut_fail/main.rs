trait Base {
    fn bump(&mut self, k: u8);
    fn get(&self) -> u8;
}

trait Mid: Base {}

struct Counter(u8);
struct Doubler(u8);

impl Base for Counter {
    fn bump(&mut self, k: u8) {
        self.0 += k;
    }
    fn get(&self) -> u8 {
        self.0
    }
}

impl Base for Doubler {
    fn bump(&mut self, k: u8) {
        self.0 += 2 * k;
    }
    fn get(&self) -> u8 {
        self.0
    }
}

impl Mid for Counter {}
impl Mid for Doubler {}

fn main() {
    let k = esbmc::any_u8();
    esbmc::assume(k < 50);
    let mut c = Counter(0);
    let mut d = Doubler(0);
    let pick = esbmc::any_bool();
    let m: &mut dyn Mid = if pick { &mut c } else { &mut d };
    let up: &mut dyn Base = m;
    up.bump(k);
    // Fails when the upcast keeps the Doubler tag and k > 0.
    assert!(up.get() == k);
}
