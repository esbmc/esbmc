/* #13861: malloc, realloc and free act through a function pointer as by name. */
#include <assert.h>
#include <stdlib.h>

struct allocator
{
  void *(*alloc)(size_t);
  void *(*resize)(void *, size_t);
  void (*release)(void *);
};
static const struct allocator a = {malloc, realloc, free};

int main(void)
{
  int *p = a.alloc(sizeof(int));
  if (!p)
    return 0;
  *p = 3;
  int *q = a.resize(p, 2 * sizeof(int));
  if (!q)
  {
    a.release(p);
    return 0;
  }
  q[1] = 4;
  assert(q[0] == 3 && q[1] == 4);
  a.release(q);
  return 0;
}
