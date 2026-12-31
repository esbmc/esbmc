// #13714: a rethrow in the handler of a try whose body ends in a return
// propagates to the enclosing try instead of re-entering its own handler.
#include <cassert>

int g(int k)
{
  if (k == 0)
    throw 1;
  return k;
}

int f(int k)
{
  try
  {
    try
    {
      return g(k);
    }
    catch (...)
    {
      throw;
    }
  }
  catch (int)
  {
    return -1;
  }
}

int main()
{
  assert(f(0) == -1);
  assert(f(2) == 2);
  return 0;
}
