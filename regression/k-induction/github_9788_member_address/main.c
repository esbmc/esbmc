#include <assert.h>
#include <stdlib.h>

/* Reduced from ldv-linux-3.0 aty128fb, which takes &info->fix in the loop.
   That address is inside *info, not info's own, so the write through info
   keeps the inductive step. */
struct info
{
  int fix[2];
  int ops;
};

static struct info *alloc_info(void)
{
  return malloc(sizeof(struct info));
}

int main(void)
{
  while (1)
  {
    struct info *info = alloc_info();
    if (!info)
      return 0;
    int *fix = &info->fix[1];
    *fix = 0;
    info->ops = 1;
    assert(info->ops == 1);
    free(info);
  }
}
