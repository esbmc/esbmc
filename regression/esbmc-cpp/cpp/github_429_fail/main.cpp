// GitHub #429: the path that calls neither noreturn function is still
// checked, and x == 100 is on it.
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
  assert(x >= 0 && x < 100);
  return 0;
}
