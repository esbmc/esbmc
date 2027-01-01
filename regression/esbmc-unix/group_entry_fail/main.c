#include <assert.h>
#include <grp.h>
#include <sys/types.h>
int main(void)
{
  struct group *a = getgrgid(1);
  if (!a)
    return 1;
  struct group *b = getgrgid(2);
  assert(a->gr_gid == 1);
  return 0;
}
