use std::future::Future;
use std::pin::Pin;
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

async fn two() -> u8 {
    Yield(false).await - 1
}
async fn given(x: u8) -> u8 {
    x
}

fn main() {
    let x = esbmc::any_u8();
    let mut f: Pin<Box<dyn Future<Output = u8>>> = if x == 0 {
        Box::pin(two())
    } else {
        Box::pin(given(x))
    };
    let mut cx = Context::from_waker(Waker::noop());
    match f.as_mut().poll(&mut cx) {
        Poll::Pending => {
            assert!(x == 1);
            assert!(f.as_mut().poll(&mut cx) == Poll::Ready(2));
        }
        Poll::Ready(v) => assert!(v == x),
    }
}
