#include <assert.h>
#include <unistd.h>

int main(void)
{
  char a[256], b[256], c[4096];
  b[255] = 7;
  if (getcwd(c, sizeof c) && gethostname(a, sizeof a) == 0)
  {
    ssize_t n = readlink("link", b, sizeof(b) - 1);
    assert(n >= -1 && n <= 255 && b[255] == 7);
  }
}
