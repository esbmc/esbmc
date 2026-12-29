use std::future::{self, Future};
use std::pin::{pin, Pin};
use std::task::{Context, Poll, Waker};

// Pending once, then ready.
struct Yield(bool);
impl Future for Yield {
    type Output = u8;
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<u8> {
        if self.0 {
            return Poll::Ready(3);
        }
        self.0 = true;
        Poll::Pending
    }
}

fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = f.as_mut().poll(&mut cx) {
            return value;
        }
    }
}

fn sum(n: u8) -> Pin<Box<dyn Future<Output = u8>>> {
    Box::pin(async move {
        if n == 0 {
            return 0;
        }
        n + sum(n - 1).await
    })
}

fn main() {
    let _ = Yield(false);
    let _ = future::pending::<()>;
    assert!(block_on(sum(1)) == 2);
}
