/* #12428: the same literal must not hide a failing assertion. */
#include <assert.h>

union bits
{
  int : 5;
};

int main(void)
{
  union bits b = {};
  (void)b;
  assert(0);
  return 0;
}
