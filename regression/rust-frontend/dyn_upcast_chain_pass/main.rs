trait Top {
    fn top(&self) -> i32;
}

trait Mid: Top {
    fn mid(&self) -> i32;
}

trait Low: Mid {
    fn low(&self) -> i32;
}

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

impl Mid for P {
    fn mid(&self) -> i32 {
        self.0 + 1
    }
}

impl Mid for Q {
    fn mid(&self) -> i32 {
        self.0 + 2
    }
}

impl Low for P {
    fn low(&self) -> i32 {
        self.0 + 3
    }
}

impl Low for Q {
    fn low(&self) -> i32 {
        self.0 + 4
    }
}

fn through_mid(m: &dyn Mid) -> i32 {
    let t: &dyn Top = m;
    t.top() + m.mid()
}

fn main() {
    let x = esbmc::any_i32();
    esbmc::assume(x > -1000 && x < 1000);
    let p = P(x);
    let q = Q(x);
    let pick = esbmc::any_bool();
    let l: &dyn Low = if pick { &p } else { &q };
    let m: &dyn Mid = l;
    let t: &dyn Top = m;
    assert!(t.top() == if pick { x } else { -x });
    assert!(m.mid() == if pick { x + 1 } else { x + 2 });
    assert!(through_mid(l) == if pick { 2 * x + 1 } else { 2 });
    let direct: &dyn Top = l;
    assert!(direct.top() == t.top());
}
