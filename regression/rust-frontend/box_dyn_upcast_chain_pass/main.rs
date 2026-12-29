// Two upcasts in a row, the second of a Box passed through a function.
trait Top {
    fn top(&self) -> i32;
}

trait Mid: Top {}

trait Low: Mid {}

struct P(i32);
struct Q(i32);

impl Top for P {
    fn top(&self) -> i32 {
        self.0
    }
}

impl Top for Q {
    fn top(&self) -> i32 {
        -self.0
    }
}

impl Mid for P {}
impl Mid for Q {}
impl Low for P {}
impl Low for Q {}

fn through(m: Box<dyn Mid>) -> Box<dyn Top> {
    m
}

fn main() {
    let v = esbmc::any_i32();
    esbmc::assume(v > 0 && v < 1000);
    let pick = esbmc::any_bool();
    let low: Box<dyn Low> = if pick { Box::new(P(v)) } else { Box::new(Q(v)) };
    let mid: Box<dyn Mid> = low;
    let top = through(mid);
    if pick {
        assert!(top.top() == v);
    } else {
        assert!(top.top() == -v);
    }
}
