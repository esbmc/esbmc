#include <assert.h>
#include <search.h>
#include <stddef.h>

int main(void)
{
  if (!hcreate(2))
    return 1;
  int one = 1, two = 2;
  ENTRY item = {"one", &one}, other = {"two", &two}, again = {"one", &two};
  assert(hsearch(item, FIND) == NULL);
  ENTRY *found = hsearch(item, ENTER);
  assert(found && *(int *)found->data == 1);
  assert(hsearch(other, ENTER));
  // The entry that has the key already keeps its data.
  found = hsearch(again, ENTER);
  assert(found->data == &one);
  hdestroy();
  return 0;
}
