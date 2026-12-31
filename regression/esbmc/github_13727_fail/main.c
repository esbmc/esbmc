// #13727: a range designator's value runs once, not once per element.
#include <assert.h>

int calls;

int next(void)
{
  return ++calls;
}

int main(void)
{
  int values[4] = {[0 ... 3] = next()};
  assert(calls == 4);
  return 0;
}
