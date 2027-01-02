#include <assert.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>
static void check(int r)
{
  assert(r == 0 || (r == -1 && errno > 0));
  errno = 0;
}
int main(void)
{
  errno = 0;
  check(access("a", R_OK));
  check(mkdir("a", 0700));
  check(chdir("a"));
  check(chmod("a", 0600));
  check(link("a", "b"));
  check(symlink("a", "c"));
  check(truncate("a", 0));
  check(ftruncate(3, 0));
  check(fsync(3));
  check(unlink("a"));
  check(rmdir("a"));
}
