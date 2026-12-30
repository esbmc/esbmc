#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <unistd.h>

int main()
{
  char name[8] = "none";
  if (!ttyname_r(0, name, sizeof(name)))
    assert(name[0] == 'n');
}
