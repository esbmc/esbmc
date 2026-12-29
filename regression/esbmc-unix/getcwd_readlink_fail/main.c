#include <assert.h>
#include <unistd.h>

int main(void)
{
  char a[4];
  ssize_t n = readlink("link", a, sizeof a);
  if (n >= 0)
    // out of bounds if the name fills the array
    a[n] = 0;
}
