#include <assert.h>
#include <string.h>
#include <unistd.h>

int main(void)
{
  char a[4];
  if (getcwd(a, sizeof a))
    assert(strlen(a) < sizeof a);
  ssize_t n = readlink("link", a, sizeof a);
  assert(n == -1 || (n > 0 && n <= 4));
}
