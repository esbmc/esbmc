#include <assert.h>
#include <stdlib.h>

struct info
{
  int fix;
  int ops;
};

int main(void)
{
  struct info *info = malloc(sizeof(struct info));
  if (!info)
    return 0;
  info->fix = 0;
  while (1)
  {
    int *fix = &info->fix;
    assert(*fix < 3);
    *fix = *fix + 1;
    info->ops = 1;
  }
}
