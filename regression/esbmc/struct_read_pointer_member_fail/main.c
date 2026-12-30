// Copying a struct through a type whose pointer member has another pointee type
// keeps the object that member points to, so the loop ends without --unwind.
#include <assert.h>
#include <stdlib.h>
struct source
{
  void *text;
  long id;
};
struct target
{
  const char *name;
  long id;
};
int main()
{
  struct target first = {"ab", 7};
  struct source *copy = malloc(sizeof(struct source));
  if (!copy)
    return 0;
  *copy = *(struct source *)&first;
  struct target t = *(struct target *)copy;
  int length = 0;
  while (t.name[length])
    length++;
  assert(length == 3 && t.id == 7);
  free(copy);
}
