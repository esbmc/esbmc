// GitHub #429: fatal and Log::fail are declared [[noreturn]] and have no
// body, so no path goes on past a call to either.
#include <cassert>

int nondet_int();
[[noreturn]] void fatal(const char *msg);

struct Log
{
  [[noreturn]] static void fail(int code);
};

int main()
{
  int x = nondet_int();
  if (x > 100)
    fatal("too big");
  if (x < 0)
    Log::fail(x);
  assert(x >= 0 && x <= 100);
  return 0;
}
