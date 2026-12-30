#include <cassert>
#include <thread>
#include <utility>

int seen = 0;

struct token
{
  int value;

  explicit token(int v) : value(v)
  {
  }
  token(const token &) = default;
  token(token &&other) : value(other.value)
  {
    other.value = 0;
  }
};

void eight(int a, char b, token c, short d, int e, token &&f, long g, int h)
{
  seen = a;
  seen = seen * 10 + b;
  seen = seen * 10 + c.value;
  seen = seen * 10 + d;
  seen = seen * 10 + e;
  seen = seen * 10 + f.value;
  seen = seen * 10 + g;
  seen = seen * 10 + h;
  c.value = 0;
}

int main()
{
  token t(3), u(6);
  std::thread(eight, 1, char(2), t, short(4), 5, std::move(u), 7L, 8).join();
  assert(seen == 12345678);
  assert(t.value == 3 && u.value == 0);
}
