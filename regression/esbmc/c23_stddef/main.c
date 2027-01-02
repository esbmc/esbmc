#include <assert.h>
#include <stddef.h>

/* C23 7.21: <stddef.h> has nullptr_t and unreachable(). */
static int sign(int x)
{
  if (x > 0)
    return 1;
  if (x <= 0)
    return -1;
  unreachable();
}

int main(void)
{
  nullptr_t none = nullptr;
  int *p = none;
  assert(p == NULL && sizeof(none) == sizeof(void *));
  assert(sign(3) == 1 && sign(0) == -1);
  return offsetof(struct { max_align_t a; }, a);
}
