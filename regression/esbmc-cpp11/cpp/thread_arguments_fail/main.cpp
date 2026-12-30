#include <cassert>
#include <thread>

int seen = 0;

void eight(int a, char b, int c, short d, int e, int f, long g, int h)
{
  seen = a;
  seen = seen * 10 + b;
  seen = seen * 10 + c;
  seen = seen * 10 + d;
  seen = seen * 10 + e;
  seen = seen * 10 + f;
  seen = seen * 10 + g;
  seen = seen * 10 + h;
}

int main()
{
  std::thread(eight, 1, char(2), 3, short(4), 5, 6, 7L, 8).join();
  assert(seen != 12345678);
}
