# The bounded-schedule rounds that --sv-comp runs first end at the violation too.
import threading

x: int = nondet_int()
done: int = 0


def work() -> None:
    global done
    done = 1


t = threading.Thread(target=work)
t.start()
t.join()
assert x * x >= 0
