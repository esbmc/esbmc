#[derive(Clone, Copy, PartialEq)]
struct Matrix {
    cells: [[i32; 2]; 2],
}

impl Matrix {
    fn transpose(self) -> Matrix {
        let [[a, b], [c, d]] = self.cells;
        Matrix {
            cells: [[a, c], [b, d]],
        }
    }
}

fn main() {
    let (b, c) = (esbmc::any_i32(), esbmc::any_i32());
    let m = Matrix {
        cells: [[1, b], [c, 4]],
    };
    assert!(m.transpose().transpose() == m);
    assert!((m.transpose() == m) == (b == c));
    assert!((Some(m.cells) == Some([[1, 2], [3, 4]])) == (b == 2 && c == 3));
}
