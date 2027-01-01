#include <assert.h>
#include <search.h>
#include <stddef.h>

int main(void)
{
  if (!hcreate(1))
    return 1;
  ENTRY one = {"one", NULL}, two = {"two", NULL};
  hsearch(one, ENTER);
  // The table may be full.
  assert(hsearch(two, ENTER));
  return 0;
}
